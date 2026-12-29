%% run_robot_ai.m — CNN-LSTM LOPO pipeline (requires Deep Learning Toolbox)
clear; clc;

files = dir('*.csv');
assert(~isempty(files), 'No CSV files found in the current folder.');

excludeCols = {'time', 'arm_voltage'};
predColsAll = {};

X_labeled = {}; Y_weight = []; G_labeled = strings(0,1);
X_xg = {}; G_xg = strings(0,1);
X_volt_all = {}; Y_volt_all = {}; G_volt_all = strings(0,1);

for i = 1:numel(files)
    fname = files(i).name;
    T = readtable(fname);
    if i == 1
        predColsAll = setdiff(T.Properties.VariableNames, excludeCols, 'stable');
    else
        assert(isempty(setdiff(predColsAll, T.Properties.VariableNames)), 'Missing columns in %s', fname);
    end

    speedVal = single(str2double(regexp(fname, '_(\d+)sp_', 'tokens', 'once')));
    rawMat = zeros(height(T), numel(predColsAll), 'single');
    for c = 1:numel(predColsAll)
        colData = T.(predColsAll{c});
        if iscell(colData) || isstring(colData) || iscategorical(colData)
            colData = str2double(string(colData));
        end
        rawMat(:, c) = single(colData);
    end

    seqX = [rawMat, repmat(speedVal, height(T), 1)].';
    voltSeq = single(T.arm_voltage(:)).';

    X_volt_all{end+1,1} = seqX; Y_volt_all{end+1,1} = voltSeq; G_volt_all(end+1,1) = string(fname); %#ok<SAGROW>
    if contains(fname, '_xg_')
        X_xg{end+1,1} = seqX; G_xg(end+1,1) = string(fname); %#ok<SAGROW>
    else
        wVal = single(str2double(regexp(fname, '^(\d+)g_', 'tokens', 'once')));
        X_labeled{end+1,1} = seqX; Y_weight(end+1,1) = wVal; G_labeled(end+1,1) = string(fname); %#ok<SAGROW>
    end
end

numFeatures = size(X_labeled{1}, 1);

optsW = trainingOptions('adam', 'MaxEpochs', 120, 'MiniBatchSize', 4, ...
    'SequencePaddingDirection', 'right', 'InitialLearnRate', 1e-3, ...
    'GradientThreshold', 1, 'Shuffle', 'every-epoch', 'Verbose', false);

oofPredW = nan(numel(Y_weight), 1);
for k = 1:numel(X_labeled)
    tr = true(numel(X_labeled), 1); tr(k) = false;
    [XTr, mu, sig] = normalizeSeqs(X_labeled(tr));
    XVa = applySeqNorm(X_labeled(k), mu, sig);
    yTr = single(Y_weight(tr)); yTr = yTr(:);

    layersW = [
        sequenceInputLayer(numFeatures, 'Name', 'in')
        convolution1dLayer(5, 32, 'Padding', 'causal', 'Name', 'conv1')
        reluLayer('Name', 'relu1')
        lstmLayer(64, 'OutputMode', 'last', 'Name', 'lstm')
        dropoutLayer(0.2, 'Name', 'drop')
        fullyConnectedLayer(1, 'Name', 'fc')
    ];

    netW = trainnet(XTr(:), yTr, layersW, 'mse', optsW);
    predK = predict(netW, toTCBDlarray(XVa));
    oofPredW(k) = double(extractdata(predK(1)));
end

fprintf('Weight LOPO-CV RMSE: %.2f g\n', sqrt(mean((double(Y_weight) - oofPredW).^2)));

[XAllW, muW, sigW] = normalizeSeqs(X_labeled);
layersWFinal = [
    sequenceInputLayer(numFeatures, 'Name', 'in')
    convolution1dLayer(5, 32, 'Padding', 'causal', 'Name', 'conv1')
    reluLayer('Name', 'relu1')
    lstmLayer(64, 'OutputMode', 'last', 'Name', 'lstm')
    dropoutLayer(0.2, 'Name', 'drop')
    fullyConnectedLayer(1, 'Name', 'fc')
];
netWFinal = trainnet(XAllW(:), single(Y_weight(:)), layersWFinal, 'mse', optsW);
XxgNorm = applySeqNorm(X_xg, muW, sigW);
xgPredW = double(extractdata(predict(netWFinal, toTCBDlarray(XxgNorm))));
disp(table(G_xg, xgPredW(:), 'VariableNames', {'File', 'Predicted_Weight_g'}));

function [XNorm, mu, sig] = normalizeSeqs(XCell)
    catAll = single(horzcat(XCell{:}));
    mu = mean(catAll, 2); sig = std(catAll, 0, 2); sig(sig < 1e-8) = 1;
    XNorm = applySeqNorm(XCell, mu, sig);
end

function XOut = applySeqNorm(XCell, mu, sig)
    XOut = cellfun(@(s) single((single(s) - mu) ./ sig), XCell, 'UniformOutput', false);
end

function XBatch = toTCBDlarray(XCell)
    XCell = cellfun(@(s) single(s.'), XCell(:), 'UniformOutput', false);
    XBatch = dlarray(cat(3, XCell{:}), 'TCB');
end
