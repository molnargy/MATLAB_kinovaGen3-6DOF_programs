function diagOut = inspect_ridge_weights_and_ood(dataDir, lambdaVal)
    arguments
        dataDir (1,1) string = pwd
        lambdaVal (1,1) double = 1e-2
    end

    featNames = [ ...
        "t2_mean", "t2_std", "t2_maxabs", ...
        "t3_mean", "t3_std", "t3_maxabs", ...
        "t5_mean", "t5_std", ...
        "c2_mean", "c3_mean", ...
        "ia_mean", "ia_std", "ia_max", ...
        "tool_z_range" ...
    ];

    dCsv = dir(fullfile(dataDir, "*.csv"));
    dTxt = dir(fullfile(dataDir, "*.txt"));
    dAll = [dCsv; dTxt];
    files = sort(string({dAll.name})');
    files = files(~startsWith(files, "lopo_", "IgnoreCase", true) & ...
                  ~contains(files, "report", "IgnoreCase", true));

    nFiles = numel(files);
    y = nan(nFiles, 1);
    speed = nan(nFiles, 1);
    X = zeros(nFiles, numel(featNames));
    valid = true(nFiles, 1);
    req = ["joint_2_torque","joint_3_torque","joint_5_torque", ...
           "joint_2_current","joint_3_current","arm_current","tool_z"];

    for i = 1:nFiles
        tokG = regexp(files(i), "(?:^|[_-])(\d+(?:\.\d+)?)[gG](?=[_-])", "tokens", "once");
        if ~isempty(tokG), y(i) = str2double(tokG{1}); end
        tokS = regexp(files(i), "(\d+)[sS][pP]", "tokens", "once");
        if ~isempty(tokS), speed(i) = str2double(tokS{1}); end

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
        X(i, :) = [mean(t2), std(t2), max(abs(t2)), mean(t3), std(t3), max(abs(t3)), ...
                   mean(t5), std(t5), mean(c2), mean(c3), mean(ia), std(ia), max(ia), range(T.tool_z)];
    end

    files = files(valid); y = y(valid); speed = speed(valid); X = X(valid, :);
    labIdx = find(~isnan(y));
    oodIdx = find(isnan(y));

    betas = zeros(numel(labIdx), numel(featNames));
    for k = 1:numel(labIdx)
        te = labIdx(k); tr = setdiff(labIdx, te);
        mu = mean(X(tr,:), 1); sd = std(X(tr,:), 0, 1); sd(sd == 0) = 1;
        mdl = fitrlinear((X(tr,:)-mu)./sd, y(tr), "Learner","leastsquares", ...
            "Regularization","ridge", "Lambda", lambdaVal);
        betas(k, :) = mdl.Beta(:)';
    end

    betaMean = mean(betas, 1);
    betaStd  = std(betas, 0, 1);

    rSpeed = nan(1, numel(featNames));
    okS = ~isnan(speed(labIdx));
    if nnz(okS) >= 3 && std(speed(labIdx(okS))) > 0
        spLab = speed(labIdx(okS));
        for j = 1:numel(featNames)
            xj = X(labIdx(okS), j);
            if std(xj) > 0
                c = corrcoef(xj, spLab);
                rSpeed(j) = c(1,2);
            end
        end
    end

    muL = mean(X(labIdx,:), 1); sdL = std(X(labIdx,:), 0, 1); sdL(sdL == 0) = 1;
    Zlab = (X(labIdx,:) - muL) ./ sdL;
    Zood = (X(oodIdx,:) - muL) ./ sdL;
    invCov = pinv(cov(Zlab) + 1e-2 * eye(size(Zlab, 2)));

    maxZ_ood  = max(abs(Zood), [], 2);
    mahal_ood = sqrt(sum((Zood * invCov) .* Zood, 2));
    mahal_lab = sqrt(sum((Zlab * invCov) .* Zlab, 2));

    fprintf("\n=== RIDGE_DIAG_START ===\n");
    fprintf("LAMBDA: %.4g | LAB_MAHAL_MED: %.2f (MAX: %.2f)\n", ...
        lambdaVal, median(mahal_lab), max(mahal_lab));
    fprintf("FEATURE | BETA_MEAN | BETA_STD | R_SPEED\n");
    [~, ord] = sort(abs(betaMean), "descend");
    for idx = ord
        fprintf("%s | %+.3f | %.3f | %+.3f\n", ...
            featNames(idx), betaMean(idx), betaStd(idx), rSpeed(idx));
    end
    fprintf("OOD_DISTANCES:\n");
    for i = 1:numel(oodIdx)
        fprintf("%s | MAX_Z=%.2f | MAHAL=%.2f\n", files(oodIdx(i)), maxZ_ood(i), mahal_ood(i));
    end
    fprintf("=== RIDGE_DIAG_END ===\n\n");

    diagOut = struct("Features", featNames, "BetaMean", betaMean, ...
        "BetaStd", betaStd, "CorrWithSpeed", rSpeed, ...
        "OODFiles", files(oodIdx), "OOD_MaxZ", maxZ_ood, "OOD_Mahal", mahal_ood, ...
        "Labeled_Mahal", mahal_lab);
end
