%% run_robot_ai.m — Full MATLAB R2026b Deep Learning Toolbox script
% Fixes & upgrades over previous drafts:
%   1) Target (y) z-score normalization inside every fold + un-normalization after predict
%   2) Sanity-check ridge baseline on per-file summary features (to spot signal vs. collapse)
%   3) `toTCBDlarray` wrapper for `dlnetwork/predict` compatibility
%   4) Sequence-to-sequence `arm_voltage` LOPO-CV baseline with safe trimming
%   5) Single-precision numeric coercion & consistent column schema across CSVs

clear; clc;

files = dir('*.csv');
assert(~isempty(files), 'No CSV files found in the current folder.');

excludeCols = {'time', 'arm_voltage'};
predColsAll = {};

% Labeled weight runs (e.g., 0g, 100g, 200g, 500g)
X_labeled = {};
Y_weight  = [];
G_labeled = strings(0, 1);
S_labeled = [];
F_summary_labeled = []; % per-file summary features for sanity-check baseline

% Mystery xg runs
X_xg = {};
G_xg = strings(0, 1);
S_xg = [];
F_summary_xg = [];

% All runs (for Stage B voltage baseline)
X_volt_all = {};
Y_volt_all = {};
G_volt_all = strings(0, 1);

%% 1. Load CSVs, enforce schema, extract metadata & summary features
for i = 1:numel(files)
    fname = files(i).name;
    T = readtable(fname);

    if i == 1
        predColsAll = setdiff(T.Properties.VariableNames, excludeCols, 'stable');
    else
        missingCols = setdiff(predColsAll, T.Properties.VariableNames);
        assert(isempty(missingCols), 'Missing expected columns in %s', fname);
    end

    % Parse speed from filename, e.g., _30sp_ -> 30
    tokSp = regexp(fname, '_(\d+)sp_', 'tokens', 'once');
    assert(~isempty(tokSp), 'Could not parse speed from filename: %s', fname);
    speedVal = single(str2double(tokSp{1}));

    % Coerce all shared predictor columns to numeric single
    rawMat = zeros(height(T), numel(predColsAll), 'single');
    for c = 1:numel(predColsAll)
        colData = T.(predColsAll{c});
        if iscell(colData) || isstring(colData) || iscategorical(colData)
            colData = str2double(string(colData));
        end
        rawMat(:, c) = single(colData);
    end

    % [Channels x TimeSteps] sequence with constant speed channel
    seqX = [rawMat, repmat(speedVal, height(T), 1)].';
    voltSeq = single(T.arm_voltage(:)).';

    % Per-file summary features: [mean(channels), std(channels), speedVal]
    featSum = [double(mean(rawMat, 1)), double(std(rawMat, 0, 1)), double(speedVal)];

    X_volt_all{end+1, 1} = seqX; %#ok<SAGROW>
    Y_volt_all{end+1, 1} = voltSeq; %#ok<SAGROW>
    G_volt_all(end+1, 1) = string(fname); %#ok<SAGROW>

    if contains(fname, '_xg_')
        X_xg{end+1, 1} = seqX; %#ok<SAGROW>
        G_xg(end+1, 1) = string(fname); %#ok<SAGROW>
        S_xg(end+1, 1) = double(speedVal); %#ok<SAGROW>
        F_summary_xg = [F_summary_xg; featSum]; %#ok<SAGROW>
    else
        tokW = regexp(fname, '^(\d+)g_', 'tokens', 'once');
        assert(~isempty(tokW), 'Could not parse weight from filename: %s', fname);
        X_labeled{end+1, 1} = seqX; %#ok<SAGROW>
        Y_weight(end+1, 1)  = single(str2double(tokW{1})); %#ok<SAGROW>
        G_labeled(end+1, 1) = string(fname); %#ok<SAGROW>
        S_labeled(end+1, 1) = double(speedVal); %#ok<SAGROW>
        F_summary_labeled = [F_summary_labeled; featSum]; %#ok<SAGROW>
    end
end

numFeatures = size(X_labeled{1}, 1);
assertChannelCounts(X_labeled, numFeatures, 'X_labeled');
assertChannelCounts(X_xg, numFeatures, 'X_xg');
assertChannelCounts(X_volt_all, numFeatures, 'X_volt_all');

%% 2. Sanity-Check Baseline: Ridge Regression on File Summaries (LOPO-CV)
yLabD = double(Y_weight(:));
oofRidgeW = nan(numel(yLabD), 1);
lam = 1.0;

for k = 1:numel(yLabD)
    tr = true(numel(yLabD), 1);
    tr(k) = false;

    Xtr = F_summary_labeled(tr, :);
    Xva = F_summary_labeled(k, :);
    ytr = yLabD(tr);

    xMu = mean(Xtr, 1);
    xSd = std(Xtr, 0, 1); xSd(xSd < 1e-8) = 1;
    XtrN = (Xtr - xMu) ./ xSd;
    XvaN = (Xva - xMu) ./ xSd;

    yMu = mean(ytr);
    ySd = std(ytr); if ySd < 1e-8, ySd = 1; end
    ytrN = (ytr - yMu) ./ ySd;

    p = size(XtrN, 2);
    beta = (XtrN.' * XtrN + lam * eye(p)) \ (XtrN.' * ytrN);
    oofRidgeW(k) = (XvaN * beta) * ySd + yMu;
end
fprintf('--- Sanity Check: Ridge Weight LOPO-CV RMSE: %.2f g ---\n', ...
    sqrt(mean((yLabD - oofRidgeW).^2)));

%% 3. Stage A: LSTM Weight Prediction (LOPO-CV, Sequence-to-One, Target-Normalized)
oofPredW = nan(numel(Y_weight), 1);

for k = 1:numel(X_labeled)
    trainIdx = true(numel(X_labeled), 1);
    trainIdx(k) = false;

    % Normalize X inside fold (no leakage)
    [XTrRaw, mu, sig] = normalizeSeqs(X_labeled(trainIdx));
    XVaRaw = applySeqNorm(X_labeled(k), mu, sig);

    XTr = toTCBCell(padSeqsToMax(XTrRaw, single(0)));
    XVa = toTCBCell(padSeqsToMax(XVaRaw, single(0)));

    % Normalize Y inside fold (prevents MSE collapse on 0-500g targets)
    yTrRaw = double(Y_weight(trainIdx)); yTrRaw = yTrRaw(:);
    yMu = mean(yTrRaw);
    ySd = std(yTrRaw); if ySd < 1e-8, ySd = 1; end
    yTrNorm = (yTrRaw - yMu) ./ ySd;

    layersW = [
        sequenceInputLayer(numFeatures, 'Name', 'in')
        convolution1dLayer(5, 16, 'Padding', 'causal', 'Name', 'conv1')
        reluLayer('Name', 'relu1')
        lstmLayer(16, 'OutputMode', 'last', 'Name', 'lstm')
        dropoutLayer(0.2, 'Name', 'drop')
        fullyConnectedLayer(1, 'Name', 'fc')
    ];

    mb = min(4, numel(XTr));
    optsFold = trainingOptions('adam', ...
        'MaxEpochs', 250, ...
        'MiniBatchSize', mb, ...
        'InitialLearnRate', 5e-4, ...
        'GradientThreshold', 1, ...
        'Shuffle', 'every-epoch', ...
        'Verbose', false);

    netW = trainnet(XTr, yTrNorm, layersW, 'mse', optsFold);
    predK = predict(netW, toTCBDlarray(XVa));
    oofPredW(k) = double(extractdata(predK(1))) * ySd + yMu;
end

fprintf('\n--- LSTM Weight LOPO-CV Results ---\n');
disp(table(G_labeled, yLabD, oofRidgeW, oofPredW, ...
    'VariableNames', {'File', 'Actual_g', 'Ridge_Pred_g', 'LSTM_Pred_g'}));
fprintf('LSTM Weight LOPO-CV RMSE: %.2f g\n', sqrt(mean((yLabD - oofPredW).^2)));

% Fit final weight model on all labeled files (target-normalized)
[XAllRaw, muW, sigW] = normalizeSeqs(X_labeled);
XAllW = toTCBCell(padSeqsToMax(XAllRaw, single(0)));

yMuW = mean(yLabD);
ySdW = std(yLabD); if ySdW < 1e-8, ySdW = 1; end
yAllWNorm = (yLabD - yMuW) ./ ySdW;

layersWFinal = [
    sequenceInputLayer(numFeatures, 'Name', 'in')
    convolution1dLayer(5, 16, 'Padding', 'causal', 'Name', 'conv1')
    reluLayer('Name', 'relu1')
    lstmLayer(16, 'OutputMode', 'last', 'Name', 'lstm')
    dropoutLayer(0.2, 'Name', 'drop')
    fullyConnectedLayer(1, 'Name', 'fc')
];

optsFinal = trainingOptions('adam', ...
    'MaxEpochs', 250, ...
    'MiniBatchSize', min(4, numel(XAllW)), ...
    'InitialLearnRate', 5e-4, ...
    'GradientThreshold', 1, ...
    'Shuffle', 'every-epoch', ...
    'Verbose', false);

netWFinal = trainnet(XAllW, yAllWNorm, layersWFinal, 'mse', optsFinal);

XxgNorm = applySeqNorm(X_xg, muW, sigW);
XxgTCB  = toTCBCell(padSeqsToMax(XxgNorm, single(0)));
xgPredRaw = double(extractdata(predict(netWFinal, toTCBDlarray(XxgTCB))));
xgPredW = xgPredRaw(:) * ySdW + yMuW;

fprintf('\n--- Mystery xg Predictions (extrapolation caveat applies) ---\n');
disp(table(G_xg, xgPredW, 'VariableNames', {'File', 'Predicted_Weight_g'}));

%% 4. Stage B: Voltage Prediction Baseline (LOPO-CV, Sequence-to-Sequence)
oofVoltRMSE = nan(numel(X_volt_all), 1);
oofVoltR2   = nan(numel(X_volt_all), 1);

for k = 1:numel(X_volt_all)
    trainIdx = true(numel(X_volt_all), 1);
    trainIdx(k) = false;

    [XTrRaw, mu, sig] = normalizeSeqs(X_volt_all(trainIdx));
    XVaRaw = applySeqNorm(X_volt_all(k), mu, sig);

    XTrPad = padSeqsToMax(XTrRaw, single(0));
    XVaPad = padSeqsToMax(XVaRaw, single(0));
    YTrPad = padSeqsToMax(Y_volt_all(trainIdx), single(0));

    XTr = toTCBCell(XTrPad);
    XVa = toTCBCell(XVaPad);

    % Normalize target voltage sequences per fold
    yCat = double(horzcat(Y_volt_all{trainIdx}));
    vMu = mean(yCat);
    vSd = std(yCat); if vSd < 1e-8, vSd = 1; end
    YTrNorm = cellfun(@(s) single((double(s) - vMu) ./ vSd), YTrPad, 'UniformOutput', false);
    yTr = toTCBCell(YTrNorm);

    layersV = [
        sequenceInputLayer(numFeatures, 'Name', 'in')
        lstmLayer(32, 'OutputMode', 'sequence', 'Name', 'lstm')
        fullyConnectedLayer(1, 'Name', 'fc')
    ];

    mbV = min(4, numel(XTr));
    optsV = trainingOptions('adam', ...
        'MaxEpochs', 80, ...
        'MiniBatchSize', mbV, ...
        'InitialLearnRate', 1e-3, ...
        'GradientThreshold', 1, ...
        'Shuffle', 'every-epoch', ...
        'Verbose', false);

    netV = trainnet(XTr, yTr, layersV, 'mse', optsV);
    predV = predict(netV, toTCBDlarray(XVa));

    origLen = numel(Y_volt_all{k});
    yTrue = double(Y_volt_all{k}(:));
    yHatRaw = double(extractdata(predV));
    nUse = min(origLen, size(yHatRaw, 1));
    yHat = yHatRaw(1:nUse, 1, 1) * vSd + vMu;
    yTrue = yTrue(1:nUse);

    oofVoltRMSE(k) = sqrt(mean((yTrue - yHat).^2));
    denom = sum((yTrue - mean(yTrue)).^2);
    if denom > 0
        oofVoltR2(k) = 1 - sum((yTrue - yHat).^2) / denom;
    else
        oofVoltR2(k) = NaN;
    end
end

fprintf('\n--- Voltage LOPO-CV Results ---\n');
disp(table(G_volt_all, oofVoltRMSE, oofVoltR2, ...
    'VariableNames', {'File', 'RMSE_V', 'R2'}));
fprintf('Voltage Mean LOPO RMSE: %.4f V\n', mean(oofVoltRMSE, 'omitnan'));

%% Local helper functions
function assertChannelCounts(seqCell, expectedC, label)
    if isempty(seqCell), return; end
    counts = cellfun(@(s) size(s, 1), seqCell);
    assert(all(counts == expectedC), ...
        '%s has inconsistent channel counts (expected %d).', label, expectedC);
end

function [XNorm, mu, sig] = normalizeSeqs(XCell)
    catAll = single(horzcat(XCell{:}));
    mu = mean(catAll, 2);
    sig = std(catAll, 0, 2);
    sig(sig < 1e-8) = 1;
    XNorm = applySeqNorm(XCell, mu, sig);
end

function XOut = applySeqNorm(XCell, mu, sig)
    XOut = cellfun(@(s) single((single(s) - mu) ./ sig), XCell, 'UniformOutput', false);
end

function XPad = padSeqsToMax(XCell, padVal)
    Tmax = max(cellfun(@(s) size(s, 2), XCell));
    C    = size(XCell{1}, 1);
    XPad = cell(numel(XCell), 1);
    for i = 1:numel(XCell)
        s = single(XCell{i});
        T = size(s, 2);
        if T < Tmax
            s = [s, repmat(padVal, C, Tmax - T)]; %#ok<AGROW>
        end
        XPad{i} = s;
    end
end

function XOut = toTCBCell(XCell)
    XOut = cellfun(@(s) permute(single(s), [2 1]), XCell, 'UniformOutput', false);
    XOut = XOut(:);
end

function XBatch = toTCBDlarray(XCell)
    XCell = cellfun(@(s) single(s), XCell(:), 'UniformOutput', false);
    arr = cat(3, XCell{:});
    XBatch = dlarray(arr, 'TCB');
end