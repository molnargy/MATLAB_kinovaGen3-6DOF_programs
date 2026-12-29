%% run_lopo_pred.m — Entry point for LOPO Ridge + Audit
clear functions; rehash;
dataDir = pwd;
report = run_lopo_and_audit(dataDir, SavePlot=true, PlotPath="lopo_audit.png");
