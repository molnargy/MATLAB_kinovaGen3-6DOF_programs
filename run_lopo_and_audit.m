function report = run_lopo_and_audit(dataDir, opts)
% RUN_LOPO_AND_AUDIT Auto-discover telemetry logs, parse mass from "g",
% run LOPO-CV (z-score fit inside each fold), and print audit console block.
    arguments
        dataDir (1,1) string = pwd
        opts.SavePlot (1,1) logical = true
        opts.PlotPath (1,1) string = "lopo_audit.png"
        opts.Lambda (1,1) double = 1e-2
    end

    dCsv = dir(fullfile(dataDir, "*.csv"));
    dTxt = dir(fullfile(dataDir, "*.txt"));
    dAll = [dCsv; dTxt];
    files = sort(string({dAll.name})');
    files = files(~startsWith(files, "lopo_", "IgnoreCase", true) & ...
                  ~contains(files, "report", "IgnoreCase", true));
    assert(~isempty(files), "No telemetry CSV/TXT files found in %s", dataDir);

    nFiles = numel(files);
    y = nan(nFiles, 1);
    X = zeros(nFiles, 14);
    metaRows = nan(nFiles, 3);
    valid = true(nFiles, 1);

    req = ["joint_2_torque","joint_3_torque","joint_5_torque", ...
           "joint_2_current","joint_3_current","arm_current","tool_z"];

    for i = 1:nFiles
        tok = regexp(files(i), "(?:^|[_-])(\d+(?:\.\d+)?)[gG](?=[_-])", "tokens", "once");
        if ~isempty(tok), y(i) = str2double(tok{1}); end

        try
            T = readtable(fullfile(dataDir, files(i)));
        catch
            valid(i) = false; continue;
        end
        if ~all(ismember(req, string(T.Properties.VariableNames)))
            valid(i) = false; continue;
        end

        t2 = T.joint_2_torque; t3 = T.joint_3_torque; t5 = T.joint_5_torque;
        c2 = T.joint_2_current; c3 = T.joint_3_current; ia = T.arm_current;
        X(i,:) = [mean(t2),std(t2),max(abs(t2)), mean(t3),std(t3),max(abs(t3)), ...
                  mean(t5),std(t5), mean(c2),mean(c3), mean(ia),std(ia),max(ia), range(T.tool_z)];
        metaRows(i,:) = [mean(t2), mean(t3), mean(ia)];
    end

    files = files(valid); y = y(valid); X = X(valid,:); metaRows = metaRows(valid,:);
    labeledIdx = find(~isnan(y));
    pred = nan(numel(files), 1);

    for k = 1:numel(labeledIdx)
        te = labeledIdx(k); tr = setdiff(labeledIdx, te);
        mu = mean(X(tr,:), 1); sd = std(X(tr,:), 0, 1); sd(sd == 0) = 1;
        mdl = fitrlinear((X(tr,:)-mu)./sd, y(tr), ...
            "Learner","leastsquares", "Regularization","ridge", "Lambda", opts.Lambda);
        pred(te) = predict(mdl, (X(te,:)-mu)./sd);
    end

    oodIdx = find(isnan(y));
    if ~isempty(oodIdx) && ~isempty(labeledIdx)
        mu = mean(X(labeledIdx,:), 1); sd = std(X(labeledIdx,:), 0, 1); sd(sd == 0) = 1;
        mdlFull = fitrlinear((X(labeledIdx,:)-mu)./sd, y(labeledIdx), ...
            "Learner","leastsquares", "Regularization","ridge", "Lambda", opts.Lambda);
        pred(oodIdx) = predict(mdlFull, (X(oodIdx,:)-mu)./sd);
    end

    resultsTbl = table(files, y, pred, 'VariableNames', {'File','TrueMass_g','PredMass_g'});
    metaTbl = table(files, metaRows(:,1), metaRows(:,2), metaRows(:,3), ...
        'VariableNames', {'File','Torque2_Mean','Torque3_Mean','Current_Mean'});
    report = analyze_lopo_predictions(resultsTbl, metaTbl, ...
        SavePlot=opts.SavePlot, PlotPath=opts.PlotPath);
end
