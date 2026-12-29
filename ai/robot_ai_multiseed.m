
%% run_robot_ai.m — Full MATLAB R2026b Deep Learning Toolbox script
% Includes:
%   1) Stage A: Multi-seed averaged LSTM weight prediction (LOPO-CV + xg inference)
%   2) Stage B: Sequence-to-sequence `arm_voltage` LOPO-CV baseline
%   3) Stage C: Sequence-to-sequence `arm_current` & electrical power (`V*I`) baselines
%   4) Fold-wise X/Y normalization, `toTCBDlarray`, consistent schema, and zero-leakage CV

clear; clc;

files = dir('*.csv');
assert(~isempty(files), 'No CSV files found in the current folder.');

excludeCols = {'time', 'arm_voltage'};
predColsAll = {};

% Labeled weight runs (e.g., 0g, 100g, 200g, 500g)
X_labeled = {};
Y_weight  = [];
G_labeled = strings(0, 1);

% Mystery xg runs
X_xg = {};
G_xg = strings(0, 1);

% All runs (for Stage B voltage & Stage C current/power baselines)
X_seq_all   = {};
Y_volt_all  = {};
Y_curr_all  = {};
Y_power_all = {};
G_all       = strings(0, 1);

seeds = [42, 101, 2026]; % multi-seed ensemble for variance reduction

%% 1. Load CSVs, enforce schema, and extract targets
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

    voltSeq  = single(T.arm_voltage(:)).';
    currSeq  = single(T.arm_current(:)).';
    powerSeq = voltSeq .* currSeq;

    X_seq_all{end+1, 1}   = seqX; %#ok<SAGROW>
    Y_volt_all{end+1, 1}  = voltSeq; %#ok<SAGROW>
    Y_curr_all{end+1, 1}  = currSeq; %#ok<SAGROW>
    Y_power_all{end+1, 1} = powerSeq; %#ok<SAGROW>
    G_all(end+1, 1)       = string(fname); %#ok<SAGROW>

    if contains(fname, '_xg_')
        X_xg{end+1, 1} = seqX; %#ok<SAGROW>
        G_xg(end+1, 1) = string(fname); %#ok<SAGROW>
    else
        tokW = regexp(fname, '^(\d+)g_', 'tokens', 'once');
        assert(~isempty(tokW), 'Could not parse weight from filename: %s', fname);
        X_labeled{end+1, 1} = seqX; %#ok<SAGROW>
        Y_weight(end+1, 1)  = single(str2double(tokW{1})); %#ok<SAGROW>
        G_labeled(end+1, 1) = string(fname); %#ok<SAGROW>
    end
end

numFeatures = size(X_labeled{1}, 1);
assertChannelCounts(X_labeled, numFeatures, 'X_labeled');
assertChannelCounts(X_xg, numFeatures, 'X_xg');
assertChannelCounts(X_seq_all, numFeatures, 'X_seq_all');

%% 2. Stage A: Multi-Seed LSTM Weight Prediction (LOPO-CV)
yLabD = double(Y_weight(:));
oofPredSeeds = nan(numel(yLabD), numel(seeds));

for sIdx = 1:numel(seeds)
    rng(seeds(sIdx));
    fprintf('Stage A (Weight) — Training seed %d (%d/%d)...\n', ...
        seeds(sIdx), sIdx, numel(seeds));

    for k = 1:numel(X_labeled)
        trainIdx = true(numel(X_labeled), 1);
        trainIdx(k) = false;

        [XTrRaw, mu, sig] = normalizeSeqs(X_labeled(trainIdx));
        XVaRaw = applySeqNorm(X_labeled(k), mu, sig);

        XTr = toTCBCell(padSeqsToMax(XTrRaw, single(0)));
        XVa = toTCBCell(padSeqsToMax(XVaRaw, single(0)));

        yTrRaw = yLabD(trainIdx);
        yMu = mean(yTrRaw);
        ySd = std(yTrRaw); if ySd < 1e-8, ySd = 1; end
        yTrNorm = (yTrRaw - yMu) ./ ySd;

        layersW = makeWeightLayers(numFeatures);
        optsFold = trainingOptions('adam', ...
            'MaxEpochs', 250, ...
            'MiniBatchSize', min(4, numel(XTr)), ...
            'InitialLearnRate', 5e-4, ...
            'GradientThreshold', 1, ...
            'Shuffle', 'every-epoch', ...
            'Verbose', false);

        netW = trainnet(XTr, yTrNorm, layersW, 'mse', optsFold);
        predK = predict(netW, toTCBDlarray(XVa));
        oofPredSeeds(k, sIdx) = double(extractdata(predK(1))) * ySd + yMu;
    end
end

oofPredW = mean(oofPredSeeds, 2);
oofStdW  = std(oofPredSeeds, 0, 2);

fprintf('\n--- Multi-Seed LSTM Weight LOPO-CV Results ---\n');
disp(table(G_labeled, yLabD, oofPredW, oofStdW, ...
    'VariableNames', {'File', 'Actual_g', 'Pred_Mean_g', 'Pred_SeedStd_g'}));
fprintf('Multi-Seed Weight LOPO-CV RMSE: %.2f g\n', sqrt(mean((yLabD - oofPredW).^2)));

% Fit final multi-seed ensemble on all labeled files and predict xg
[XAllRaw, muW, sigW] = normalizeSeqs(X_labeled);
XAllW = toTCBCell(padSeqsToMax(XAllRaw, single(0)));

yMuW = mean(yLabD);
ySdW = std(yLabD); if ySdW < 1e-8, ySdW = 1; end
yAllWNorm = (yLabD - yMuW) ./ ySdW;

XxgNorm = applySeqNorm(X_xg, muW, sigW);
XxgTCB  = toTCBCell(padSeqsToMax(XxgNorm, single(0)));
xgDl    = toTCBDlarray(XxgTCB);

xgPredSeeds = nan(numel(X_xg), numel(seeds));
for sIdx = 1:numel(seeds)
    rng(seeds(sIdx));
    layersWFinal = makeWeightLayers(numFeatures);
    optsFinal = trainingOptions('adam', ...
        'MaxEpochs', 250, ...
        'MiniBatchSize', min(4, numel(XAllW)), ...
        'InitialLearnRate', 5e-4, ...
        'GradientThreshold', 1, ...
        'Shuffle', 'every-epoch', ...
        'Verbose', false);

    netWFinal = trainnet(XAllW, yAllWNorm, layersWFinal, 'mse', optsFinal);
    rawXg = double(extractdata(predict(netWFinal, xgDl)));
    xgPredSeeds(:, sIdx) = rawXg(:) * ySdW + yMuW;
end

xgPredMean = mean(xgPredSeeds, 2);
xgPredStd  = std(xgPredSeeds, 0, 2);

fprintf('\n--- Mystery xg Multi-Seed Predictions (extrapolation caveat applies) ---\n');
disp(table(G_xg, xgPredMean, xgPredStd, ...
    'VariableNames', {'File', 'Pred_Mean_g', 'Pred_SeedStd_g'}));

%% 3. Stage B: Sequence-to-Sequence `arm_voltage` Baseline (LOPO-CV)
[voltTbl, voltMeanRMSE] = evalSeqTargetLOPO( ...
    X_seq_all, Y_volt_all, G_all, numFeatures, 'Voltage_V', 80, 1e-3);
fprintf('\n--- Stage B: arm_voltage LOPO-CV Results ---\n');
disp(voltTbl);
fprintf('Voltage Mean LOPO RMSE: %.4f V\n', voltMeanRMSE);

%% 4. Stage C: Follow-Up Targets (`arm_current` & Electrical Power V*I)
[currTbl, currMeanRMSE] = evalSeqTargetLOPO( ...
    X_seq_all, Y_curr_all, G_all, numFeatures, 'Current_A', 80, 1e-3);
fprintf('\n--- Stage C1: arm_current LOPO-CV Results ---\n');
disp(currTbl);
fprintf('Current Mean LOPO RMSE: %.4f A\n', currMeanRMSE);

[pwrTbl, pwrMeanRMSE] = evalSeqTargetLOPO( ...
    X_seq_all, Y_power_all, G_all, numFeatures, 'Power_W', 80, 1e-3);
fprintf('\n--- Stage C2: Electrical Power (V*I) LOPO-CV Results ---\n');
disp(pwrTbl);
fprintf('Power Mean LOPO RMSE: %.4f W\n', pwrMeanRMSE);

%% Local helper functions
function layers = makeWeightLayers(numFeatures)
    layers = [
        sequenceInputLayer(numFeatures, 'Name', 'in')
        convolution1dLayer(5, 16, 'Padding', 'causal', 'Name', 'conv1')
        reluLayer('Name', 'relu1')
        lstmLayer(16, 'OutputMode', 'last', 'Name', 'lstm')
        dropoutLayer(0.2, 'Name', 'drop')
        fullyConnectedLayer(1, 'Name', 'fc')
    ];
end

function [resTbl, meanRMSE] = evalSeqTargetLOPO(XAll, YAll, GAll, numFeatures, unitLabel, maxEpochs, lr)
    nFiles = numel(XAll);
    oofRMSE = nan(nFiles, 1);
    oofR2   = nan(nFiles, 1);

    for k = 1:nFiles
        trainIdx = true(nFiles, 1);
        trainIdx(k) = false;

        [XTrRaw, mu, sig] = normalizeSeqs(XAll(trainIdx));
        XVaRaw = applySeqNorm(XAll(k), mu, sig);

        XTrPad = padSeqsToMax(XTrRaw, single(0));
        XVaPad = padSeqsToMax(XVaRaw, single(0));
        YTrPad = padSeqsToMax(YAll(trainIdx), single(0));

        XTr = toTCBCell(XTrPad);
        XVa = toTCBCell(XVaPad);

        yCat = double(horzcat(YAll{trainIdx}));
        yMu = mean(yCat);
        ySd = std(yCat); if ySd < 1e-8, ySd = 1; end
        YTrNorm = cellfun(@(s) single((double(s) - yMu) ./ ySd), YTrPad, 'UniformOutput', false);
        yTr = toTCBCell(YTrNorm);

        layersSeq = [
            sequenceInputLayer(numFeatures, 'Name', 'in')
            lstmLayer(32, 'OutputMode', 'sequence', 'Name', 'lstm')
            fullyConnectedLayer(1, 'Name', 'fc')
        ];

        optsSeq = trainingOptions('adam', ...
            'MaxEpochs', maxEpochs, ...
            'MiniBatchSize', min(4, numel(XTr)), ...
            'InitialLearnRate', lr, ...
            'GradientThreshold', 1, ...
            'Shuffle', 'every-epoch', ...
            'Verbose', false);

        netSeq = trainnet(XTr, yTr, layersSeq, 'mse', optsSeq);
        predSeq = predict(netSeq, toTCBDlarray(XVa));

        origLen = numel(YAll{k});
        yTrue = double(YAll{k}(:));
        yHatRaw = double(extractdata(predSeq));
        nUse = min(origLen, size(yHatRaw, 1));
        yHat = yHatRaw(1:nUse, 1, 1) * ySd + yMu;
        yTrue = yTrue(1:nUse);

        oofRMSE(k) = sqrt(mean((yTrue - yHat).^2));
        denom = sum((yTrue - mean(yTrue)).^2);
        if denom > 0
            oofR2(k) = 1 - sum((yTrue - yHat).^2) / denom;
        else
            oofR2(k) = NaN;
        end
    end

    resTbl = table(GAll, oofRMSE, oofR2, ...
        'VariableNames', {'File', ['RMSE_' unitLabel], 'R2'});
    meanRMSE = mean(oofRMSE, 'omitnan');
end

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

