%% run_robot_ml.m — Statistics & Machine Learning Toolbox pipeline (MATLAB R2026b)
clear; clc;

files = dir('*.csv');
assert(~isempty(files), 'No CSV files found in the current folder.');

excludeCols = {'time', 'arm_voltage'};
predColsAll = {};

% File-level weight dataset (LOPO-CV)
F_lab = []; Y_w = []; G_lab = strings(0,1);
F_xg  = []; G_xg  = strings(0,1);

% Row-level signal dataset (grouped CV by file)
X_rows = []; G_rows = strings(0,1);
Y_volt = []; Y_curr = []; Y_pwr = [];

for i = 1:numel(files)
    fname = files(i).name;
    T = rmmissing(readtable(fname));

    if i == 1
        predColsAll = setdiff(T.Properties.VariableNames, excludeCols, 'stable');
    else
        assert(isempty(setdiff(predColsAll, T.Properties.VariableNames)), ...
            'Column mismatch in %s', fname);
    end

    speedVal = str2double(regexp(fname, '_(\d+)sp_', 'tokens', 'once'));
    rawMat = double(table2array(T(:, predColsAll)));
    featRows = [rawMat, repmat(speedVal, height(T), 1)];

    % File summary features (mean + std + speed)
    fSum = [mean(rawMat, 1), std(rawMat, 0, 1), speedVal];

    % Accumulate row-level targets
    v = double(T.arm_voltage);
    c = double(T.arm_current);
    X_rows = [X_rows; featRows]; %#ok<AGROW>
    G_rows = [G_rows; repmat(string(fname), height(T), 1)]; %#ok<AGROW>
    Y_volt = [Y_volt; v]; %#ok<AGROW>
    Y_curr = [Y_curr; c]; %#ok<AGROW>
    Y_pwr  = [Y_pwr;  v .* c]; %#ok<AGROW>

    if contains(fname, '_xg_')
        F_xg = [F_xg; fSum]; %#ok<AGROW>
        G_xg = [G_xg; string(fname)]; %#ok<AGROW>
    else
        wVal = str2double(regexp(fname, '^(\d+)g_', 'tokens', 'once'));
        F_lab = [F_lab; fSum]; %#ok<AGROW>
        Y_w   = [Y_w; wVal]; %#ok<AGROW>
        G_lab = [G_lab; string(fname)]; %#ok<AGROW>
    end
end

%% 1. Weight Prediction (Leave-One-File-Out Ridge + Bagged Trees)
nFiles = numel(Y_w);
oofRidge = nan(nFiles, 1);
oofBag   = nan(nFiles, 1);
lam = 5.0;

treeTpl = templateTree('PredictorSelection', 'interaction-curvature', 'Reproducible', true);

for k = 1:nFiles
    tr = true(nFiles, 1); tr(k) = false;
    Xtr = F_lab(tr, :); Xva = F_lab(k, :);
    ytr = Y_w(tr);

    xMu = mean(Xtr, 1); xSd = std(Xtr, 0, 1); xSd(xSd < 1e-8) = 1;
    XtrN = (Xtr - xMu) ./ xSd;
    XvaN = (Xva - xMu) ./ xSd;

    yMu = mean(ytr); ySd = std(ytr); if ySd < 1e-8, ySd = 1; end
    ytrN = (ytr - yMu) ./ ySd;

    % Ridge
    beta = (XtrN.' * XtrN + lam * eye(size(XtrN, 2))) \ (XtrN.' * ytrN);
    oofRidge(k) = (XvaN * beta) * ySd + yMu;

    % Bagged Trees (RF)
    rng(1);
    mdlBag = fitrensemble(XtrN, ytrN, 'Method', 'Bag', 'NumLearningCycles', 150, 'Learners', treeTpl);
    oofBag(k) = predict(mdlBag, XvaN) * ySd + yMu;
end

fprintf('\n--- Weight LOPO-CV ---\n');
disp(table(G_lab, Y_w, oofRidge, oofBag, ...
    'VariableNames', {'File', 'Actual_g', 'Ridge_g', 'Bag_g'}));
fprintf('Ridge RMSE: %.2f g | Bagged Trees RMSE: %.2f g\n', ...
    sqrt(mean((Y_w - oofRidge).^2)), sqrt(mean((Y_w - oofBag).^2)));

% Fit full Ridge on labeled files for directional xg check
xMu = mean(F_lab, 1); xSd = std(F_lab, 0, 1); xSd(xSd < 1e-8) = 1;
XlabN = (F_lab - xMu) ./ xSd;
XxgN  = (F_xg  - xMu) ./ xSd;
yMu = mean(Y_w); ySd = std(Y_w); if ySd < 1e-8, ySd = 1; end
betaFull = (XlabN.' * XlabN + lam * eye(size(XlabN, 2))) \ (XlabN.' * ((Y_w - yMu) ./ ySd));
xgPredRidge = (XxgN * betaFull) * ySd + yMu;
fprintf('\n--- Directional xg Ridge Estimates (extrapolation caveat) ---\n');
disp(table(G_xg, xgPredRidge, 'VariableNames', {'File', 'Ridge_Pred_g'}));

%% 2. Grouped LOPO-CV for Row-Level Electrical Targets
evalGroupedRF(X_rows, Y_volt, G_rows, 'arm_voltage', treeTpl);
evalGroupedRF(X_rows, Y_curr, G_rows, 'arm_current', treeTpl);
evalGroupedRF(X_rows, Y_pwr,  G_rows, 'power_W',     treeTpl);

function evalGroupedRF(X, y, groups, name, treeTpl)
    uG = unique(groups);
    oof = nan(size(y));
    for k = 1:numel(uG)
        tr = groups ~= uG(k);
        rng(1);
        mdl = fitrensemble(X(tr, :), y(tr), 'Method', 'Bag', ...
            'NumLearningCycles', 100, 'Learners', treeTpl);
        oof(~tr) = predict(mdl, X(~tr, :));
    end
    r2   = 1 - sum((y - oof).^2) / sum((y - mean(y)).^2);
    rmse = sqrt(mean((y - oof).^2));
    mae  = mean(abs(y - oof));
    fprintf('%-12s -> Grouped LOPO R2 = %.4f | RMSE = %.4f | MAE = %.4f\n', ...
        name, r2, rmse, mae);
end