%% run_robot_ai_fallback.m — Ridge baseline for weight + voltage LOPO (no Deep Learning Toolbox required)
clear; clc;

files = dir('*.csv');
assert(~isempty(files), 'No CSV files found in the current folder.');
excludeCols = {'time', 'arm_voltage'};

X_lab = []; Y_w = []; G_lab = strings(0,1);
X_xg  = []; G_xg  = strings(0,1);
X_all = []; Y_v = []; G_all = strings(0,1);

for i = 1:numel(files)
    fname = files(i).name;
    T = readtable(fname);
    speedVal = str2double(regexp(fname, '_(\d+)sp_', 'tokens', 'once'));
    cols = setdiff(T.Properties.VariableNames, excludeCols, 'stable');
    feat = [table2array(T(:, cols)), repmat(speedVal, height(T), 1)];

    X_all = [X_all; feat]; %#ok<AGROW>
    Y_v   = [Y_v; T.arm_voltage]; %#ok<AGROW>
    G_all = [G_all; repmat(string(fname), height(T), 1)]; %#ok<AGROW>

    if contains(fname, '_xg_')
        X_xg = [X_xg; feat]; G_xg = [G_xg; repmat(string(fname), height(T), 1)]; %#ok<AGROW>
    else
        wVal = str2double(regexp(fname, '^(\d+)g_', 'tokens', 'once'));
        X_lab = [X_lab; feat]; %#ok<AGROW>
        Y_w   = [Y_w; repmat(wVal, height(T), 1)]; %#ok<AGROW>
        G_lab = [G_lab; repmat(string(fname), height(T), 1)]; %#ok<AGROW>
    end
end

lam = 1e-2;
uFiles = unique(G_lab); oofW = nan(size(Y_w));
for k = 1:numel(uFiles)
    tr = G_lab ~= uFiles(k);
    mu = mean(X_lab(tr,:), 1); sd = std(X_lab(tr,:), 0, 1); sd(sd < 1e-8) = 1;
    Xtr = (X_lab(tr,:) - mu) ./ sd; Xva = (X_lab(~tr,:) - mu) ./ sd;
    ytr = Y_w(tr);
    beta = (Xtr.'*Xtr + lam*eye(size(Xtr,2))) \ (Xtr.'*(ytr - mean(ytr)));
    oofW(~tr) = mean(ytr) + Xva*beta;
end
fprintf('Weight LOPO RMSE: %.2f g\n', sqrt(mean((Y_w - oofW).^2)));

mu = mean(X_lab, 1); sd = std(X_lab, 0, 1); sd(sd < 1e-8) = 1;
Xtr = (X_lab - mu) ./ sd;
betaW = (Xtr.'*Xtr + lam*eye(size(Xtr,2))) \ (Xtr.'*(Y_w - mean(Y_w)));
predXg = mean(Y_w) + ((X_xg - mu) ./ sd) * betaW;
disp(groupsummary(table(G_xg, predXg), 'G_xg', 'mean', 'predXg'));
