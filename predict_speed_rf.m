%% predict_speed_rf.m — Predict speed_pct from torques + arm_voltage (Grouped LOPO-CV)
clear; clc;

files = dir('*.csv');
assert(~isempty(files), 'No CSV files found in the current folder.');

torqueCols = {'joint_1_torque','joint_2_torque','joint_3_torque', ...
              'joint_4_torque','joint_5_torque','joint_6_torque'};
predCols = [torqueCols, {'arm_voltage'}];

X_all = []; Y_speed = []; G_file = strings(0, 1);
for i = 1:numel(files)
    fname = files(i).name;
    T = rmmissing(readtable(fname));
    tokSp = regexp(fname, '_(\d+)sp_', 'tokens', 'once');
    assert(~isempty(tokSp), 'Could not parse speed from %s', fname);
    speedVal = str2double(tokSp{1});

    X_all   = [X_all; double(table2array(T(:, predCols)))]; %#ok<AGROW>
    Y_speed = [Y_speed; repmat(speedVal, height(T), 1)]; %#ok<AGROW>
    G_file  = [G_file; repmat(string(fname), height(T), 1)]; %#ok<AGROW>
end

treeTpl = templateTree('PredictorSelection', 'interaction-curvature', 'Reproducible', true);
uFiles = unique(G_file);
oofPred = nan(size(Y_speed));

for k = 1:numel(uFiles)
    tr = G_file ~= uFiles(k);
    rng(1);
    mdl = fitrensemble(X_all(tr, :), Y_speed(tr), ...
        'Method', 'Bag', 'NumLearningCycles', 200, 'Learners', treeTpl);
    oofPred(~tr) = predict(mdl, X_all(~tr, :));
end

r2   = 1 - sum((Y_speed - oofPred).^2) / sum((Y_speed - mean(Y_speed)).^2);
rmse = sqrt(mean((Y_speed - oofPred).^2));
mae  = mean(abs(Y_speed - oofPred));
fprintf('Speed LOPO-CV -> R2 = %.4f | RMSE = %.2f sp | MAE = %.2f sp\n', r2, rmse, mae);

fileActual = arrayfun(@(g) mean(Y_speed(G_file == g)), uFiles);
filePred   = arrayfun(@(g) mean(oofPred(G_file == g)), uFiles);
disp(table(uFiles, fileActual, filePred, 'VariableNames', {'File', 'Actual_sp', 'Pred_Mean_sp'}));
