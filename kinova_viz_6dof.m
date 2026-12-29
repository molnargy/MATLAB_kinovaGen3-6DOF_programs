%% kinova_viz_6dof.m — Import 6-DOF Kinova Gen3 URDF + STL meshes and animate
simRoot  = "G:\kinova project\ai\robot_simulation";
urdfPath = fullfile(simRoot, "arms", "gen3", "6dof", "urdfs", "GEN3-6DOF_VISION_URDF_ARM_V01.urdf");
meshDir  = fullfile(simRoot, "arms", "gen3", "6dof", "meshes");

assert(isfile(urdfPath), "URDF not found: %s", urdfPath);
assert(isfolder(meshDir), "Meshes folder not found: %s", meshDir);

txt = fileread(urdfPath);
pkgRoot = strrep(fullfile(simRoot, ""), "\", "/");
if ~endsWith(pkgRoot, "/"), pkgRoot = pkgRoot + "/"; end
txtFixed = regexprep(txt, "package://kortex_description/", pkgRoot);

tmpUrdf = fullfile(tempdir, "gen3_6dof_vision_fixed.urdf");
fid = fopen(tmpUrdf, "w");
fwrite(fid, txtFixed);
fclose(fid);

gen3_6dof = importrobot(tmpUrdf);
gen3_6dof.DataFormat = "row";
gen3_6dof.Gravity = [0 0 -9.81];

visCounts = cellfun(@(b) numel(b.Visuals), gen3_6dof.Bodies);
disp(visCounts);
assert(any(visCounts > 0), "Still 0 visuals attached—check mesh filenames inside the URDF.");

qHome = homeConfiguration(gen3_6dof);
qHome = qHome(:).';
assert(numel(qHome) == 6, "Expected 6 joints, got %d.", numel(qHome));

fig = figure("Name", "Kinova Gen3 6-DOF Vision");
ax = show(gen3_6dof, qHome, "Visuals", "on", "Frames", "off", ...
    "PreservePlot", false, FastUpdate=true);
view(ax, 3); axis(ax, "equal"); axis(ax, "vis3d"); drawnow;

qTarget  = deg2rad([0 0 -90 0 60 0]);
qTarget2 = deg2rad([0 0 -90 0 -60 0]);
waypoints = [qHome; qTarget; qTarget2; qHome];
nSteps = 150;
pauseAtPose = 0.2;
maxLoops = inf;

loopCount = 0;
while loopCount < maxLoops
    loopCount = loopCount + 1;
    for seg = 1:(size(waypoints, 1) - 1)
        qTraj = waypoints(seg, :) + linspace(0, 1, nSteps).' * (waypoints(seg+1, :) - waypoints(seg, :));
        for i = 1:nSteps
            if ~isgraphics(fig) || ~isgraphics(ax), return; end
            show(gen3_6dof, qTraj(i, :), "Parent", ax, "Visuals", "on", ...
                "Frames", "off", "PreservePlot", false, FastUpdate=true);
            drawnow limitrate;
        end
        if pauseAtPose > 0 && isgraphics(fig), pause(pauseAtPose); end
    end
end
