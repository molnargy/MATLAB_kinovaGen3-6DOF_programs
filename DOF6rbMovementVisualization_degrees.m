%% kinova_gen3_6dof_loop.m — Kinova Gen3 6-DOF URDF animation (qTarget base -> qTarget2 -> qTarget loop)
clear; clc;

simRoot  = "G:\kinova project\ai\robot_simulation";
urdfPath = fullfile(simRoot, "arms", "gen3", "6dof", "urdfs", "GEN3-6DOF_VISION_URDF_ARM_V01.urdf");
meshDir  = fullfile(simRoot, "arms", "gen3", "6dof", "meshes");

assert(isfile(urdfPath), "URDF not found: %s", urdfPath);
assert(isfolder(meshDir), "Meshes folder not found: %s", meshDir);

% Rewrite package://kortex_description/ into a temp URDF so the original stays untouched
txt = fileread(urdfPath);
pkgRoot = strrep(fullfile(simRoot, ""), "\", "/");
if ~endsWith(pkgRoot, "/"), pkgRoot = pkgRoot + "/"; end
txtFixed = regexprep(txt, "package://kortex_description/", pkgRoot);

tmpUrdf = fullfile(tempdir, "gen3_6dof_vision_fixed.urdf");
fid = fopen(tmpUrdf, "w");
assert(fid ~= -1, "Failed to open temp URDF: %s", tmpUrdf);
fwrite(fid, txtFixed);
fclose(fid);

% Import and verify visual meshes attached to bodies
gen3_6dof = importrobot(tmpUrdf);
gen3_6dof.DataFormat = "row";
gen3_6dof.Gravity = [0 0 -9.81];

visCounts = cellfun(@(b) numel(b.Visuals), gen3_6dof.Bodies);
disp(visCounts);
assert(any(visCounts > 0), "Still 0 visuals attached—check mesh filenames inside the URDF.");

% Home pose & joint-space setup (matches 6-DOF CSV joint count)
qHome = homeConfiguration(gen3_6dof);
qHome = qHome(:).';
nJoints = numel(qHome);
assert(nJoints == 6, "Expected 6 joints, got %d.", nJoints);

qTarget  = deg2rad([0 0 -90 0 60 0]);   % base pose
qTarget2 = deg2rad([0 0 -90 0 -60 0]);  % alternate pose
assert(numel(qTarget) == nJoints && numel(qTarget2) == nJoints, ...
    "Targets must have %d joint values.", nJoints);

fig = figure("Name", "Kinova Gen3 6-DOF Vision");
ax = show(gen3_6dof, qHome, "Visuals", "on", "Frames", "off", ...
    "PreservePlot", false, FastUpdate=true);
view(ax, 3);
axis(ax, "equal");
axis(ax, "vis3d");
drawnow;

nSteps      = 150;    % steps per segment
pauseAtPose = 0.2;    % seconds to hold at each pose (0 for continuous)
maxLoops    = inf;    % set to a finite integer (e.g. 5) to stop automatically

% Move from home to the base pose (qTarget) once
if ~animateSegment(gen3_6dof, fig, ax, qHome, qTarget, nSteps, pauseAtPose)
    return;
end

% Loop: qTarget -> qTarget2 -> qTarget -> ...
loopCount = 0;
while loopCount < maxLoops
    loopCount = loopCount + 1;

    if ~animateSegment(gen3_6dof, fig, ax, qTarget, qTarget2, nSteps, pauseAtPose)
        return;
    end
    if ~animateSegment(gen3_6dof, fig, ax, qTarget2, qTarget, nSteps, pauseAtPose)
        return;
    end
end

function ok = animateSegment(robot, fig, ax, qStart, qEnd, nSteps, pauseAtPose)
ok = false;
delta = qEnd - qStart;
qTraj = qStart + linspace(0, 1, nSteps).' * delta;

for i = 1:nSteps
    if ~isgraphics(fig) || ~isgraphics(ax)
        return;
    end
    show(robot, qTraj(i, :), "Parent", ax, "Visuals", "on", ...
        "Frames", "off", "PreservePlot", false, FastUpdate=true);
    drawnow limitrate;
end

if pauseAtPose > 0 && isgraphics(fig)
    pause(pauseAtPose);
end
ok = true;
end