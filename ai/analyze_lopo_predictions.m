function report = analyze_lopo_predictions(resultsTbl, metaTbl, opts)
% ANALYZE_LOPO_PREDICTIONS Human-readable audit of real vs. predicted mass
    arguments
        resultsTbl table
        metaTbl table = table()
        opts.SavePlot (1,1) logical = true
        opts.PlotPath (1,1) string = "lopo_real_vs_pred_audit.png"
    end

    reqCols = ["File", "TrueMass_g", "PredMass_g"];
    assert(all(ismember(reqCols, string(resultsTbl.Properties.VariableNames))), ...
        "resultsTbl must contain File, TrueMass_g, and PredMass_g.");

    T = resultsTbl;
    if ~isempty(metaTbl) && ismember("File", string(metaTbl.Properties.VariableNames))
        T = outerjoin(T, metaTbl, "Keys", "File", "MergeKeys", true);
    end

    isXG = contains(string(T.File), "xg", "IgnoreCase", true);
    T.Is_OOD_xg = isXG;
    T.Error_g    = T.PredMass_g - T.TrueMass_g;
    T.AbsError_g = abs(T.Error_g);
    T.RelErr_pct = 100 * T.AbsError_g ./ max(T.TrueMass_g, 1);

    labeledMask = ~isXG & ~isnan(T.TrueMass_g) & ~isnan(T.PredMass_g);
    yTrue = T.TrueMass_g(labeledMask);
    yPred = T.PredMass_g(labeledMask);

    rmse = sqrt(mean((yPred - yTrue).^2));
    mae  = mean(abs(yPred - yTrue));
    bias = mean(yPred - yTrue);
    if numel(yTrue) >= 2 && std(yTrue) > 0 && std(yPred) > 0
        rMat = corrcoef(yTrue, yPred);
        rVal = rMat(1,2);
    else
        rVal = NaN;
    end

    classes = unique(yTrue);
    classMeans = arrayfun(@(c) mean(yPred(yTrue == c)), classes);
    isMonotonic = numel(classMeans) > 1 && all(diff(classMeans) > 0);

    if opts.SavePlot && ~isempty(yTrue)
        fig = figure("Visible", "off", "Position", [100 100 1200 450]);
        tiledlayout(1, 3, "TileSpacing", "compact", "Padding", "compact");

        ax1 = nexttile;
        scatter(ax1, yTrue, yPred, 65, "filled"); hold(ax1, "on");
        lims = [min([yTrue; yPred])-20, max([yTrue; yPred])+20];
        plot(ax1, lims, lims, "--k", "LineWidth", 1.2);
        xlabel(ax1, "Real Mass (g)"); ylabel(ax1, "Predicted Mass (g)");
        title(ax1, sprintf("Real vs Pred (RMSE=%.1f g, r=%.3f)", rmse, rVal));
        grid(ax1, "on"); axis(ax1, "equal"); xlim(ax1, lims); ylim(ax1, lims);

        ax2 = nexttile;
        boxplot(ax2, yPred - yTrue, yTrue);
        yline(ax2, 0, "--k");
        xlabel(ax2, "True Mass Class (g)"); ylabel(ax2, "Prediction Error (g)");
        title(ax2, sprintf("Bias=%.1f g | Monotonic=%d", bias, isMonotonic));
        grid(ax2, "on");

        ax3 = nexttile;
        if all(ismember(["Torque2_Mean","Current_Mean"], string(T.Properties.VariableNames)))
            hold(ax3, "on");
            ok = ~isnan(T.Torque2_Mean) & ~isnan(T.Current_Mean);
            labMask = ok & ~logical(T.Is_OOD_xg);
            oodMask = ok & logical(T.Is_OOD_xg);
            hLeg = gobjects(0); legLabels = strings(0);
            if any(labMask)
                hLab = scatter(ax3, T.Torque2_Mean(labMask), T.Current_Mean(labMask), ...
                    65, "filled", "MarkerFaceColor", [0.00 0.45 0.74]);
                hLeg(end+1) = hLab; legLabels(end+1) = "Labeled"; %#ok<AGROW>
            end
            if any(oodMask)
                hOod = scatter(ax3, T.Torque2_Mean(oodMask), T.Current_Mean(oodMask), ...
                    85, "filled", "Marker", "^", "MarkerFaceColor", [0.85 0.33 0.10]);
                hLeg(end+1) = hOod; legLabels(end+1) = "OOD (11cm\_xg)"; %#ok<AGROW>
            end
            xlabel(ax3, "Mean joint\_2\_torque (N·m)");
            ylabel(ax3, "Mean arm\_current (A)");
            title(ax3, "OOD Check: 11cm\_xg vs Labeled");
            grid(ax3, "on");
            if ~isempty(hLeg), legend(ax3, hLeg, legLabels, "Location", "best"); end
            hold(ax3, "off");
        else
            bar(ax3, categorical(T.File), T.PredMass_g);
            ylabel(ax3, "Predicted Mass (g)"); grid(ax3, "on");
        end

        exportgraphics(fig, opts.PlotPath, "Resolution", 150);
        close(fig);
    end

    T = sortrows(T, ["Is_OOD_xg", "TrueMass_g", "File"]);

    fprintf("\n=== FEEDBACK_CONSOLE_START ===\n");
    fprintf("LABELED_N: %d | OOD_XG_N: %d\n", nnz(labeledMask), nnz(isXG));
    fprintf("METRICS: RMSE=%.2f g | MAE=%.2f g | Bias=%.2f g | r=%.3f | Monotonic=%d\n", ...
        rmse, mae, bias, rVal, isMonotonic);
    fprintf("CLASS_MEANS: ");
    for k = 1:numel(classes)
        fprintf("%.0fg->%.1fg ", classes(k), classMeans(k));
    end
    fprintf("\n");
    fprintf("FILE | TRUE_g | PRED_g | ERR_g | ABS_ERR_g | REL_PCT | OOD_XG\n");
    for i = 1:height(T)
        fprintf("%s | %.0f | %.1f | %.1f | %.1f | %.1f%% | %d\n", ...
            string(T.File(i)), T.TrueMass_g(i), T.PredMass_g(i), ...
            T.Error_g(i), T.AbsError_g(i), T.RelErr_pct(i), T.Is_OOD_xg(i));
    end
    fprintf("=== FEEDBACK_CONSOLE_END ===\n\n");

    report = struct("Table", T, "RMSE", rmse, "MAE", mae, "Bias", bias, ...
                    "PearsonR", rVal, "IsMonotonic", isMonotonic);
end
