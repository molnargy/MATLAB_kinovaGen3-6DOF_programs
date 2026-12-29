clear; clc;

files = dir('*.csv');
assert(~isempty(files), 'No CSV files found.');

allTables = {};
for i = 1:numel(files)
    fname = files(i).name;
    T = readtable(fname);

    % Metadata (keep out of predictors)
    T.source_file = repmat(string(fname), height(T), 1);

    tokSp = regexp(fname, '_(\d+)sp_', 'tokens', 'once');
    T.speed_pct = repmat(str2double(tokSp{1}), height(T), 1);

    if contains(fname, '_xg_')
        T.weight_g = nan(height(T), 1);
    else
        tokW = regexp(fname, '^(\d+)g_', 'tokens', 'once');
        T.weight_g = repmat(str2double(tokW{1}), height(T), 1);
    end

    allTables{end+1} = T; %#ok<AGROW>
end

data = vertcat(allTables{:});

% Example A: Weight table (labeled runs only, no leakage/ID columns)
dropForWeight = {'time', 'source_file', 'arm_voltage'};
weightVars = setdiff(data.Properties.VariableNames, dropForWeight, 'stable');
trainW = data(~isnan(data.weight_g), weightVars);

% Example B: Current/electrical table (drop weight_g and time; drop arm_voltage if testing baseline)
dropForCurr = {'time', 'source_file', 'weight_g', 'arm_voltage'};
currVars = setdiff(data.Properties.VariableNames, dropForCurr, 'stable');
trainCurr = data(:, currVars);

% Keep separate group vectors for your own LOPO-CV checks
groupsW = data.source_file(~isnan(data.weight_g));
groupsAll = data.source_file;