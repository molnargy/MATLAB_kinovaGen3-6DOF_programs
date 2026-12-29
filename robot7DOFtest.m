%robot = loadrobot kinovaGen3;
%show(robot);
% Load the Kinova Gen3 rigid body tree model
rb = loadrobot("kinovaGen3", "DataFormat", "row", ...
    "Gravity", [0 0 -9.81]);

% Visualize the home configuration
qHome = homeConfiguration(rb);
show(rb, qHome);

% Move end-effector to a target pose using inverse kinematics
targetPose = trvec2tform([0.4, 0, 0.6]) * axang2tform([0 1 0 pi]);
ik = inverseKinematics('RigidBodyTree', rb);
qTarget = ik("EndEffector_Link", targetPose, [1 1 1 1 1 1], qHome);
show(rb, qTarget);   

% Visualize the home configuration
qHome = homeConfiguration(rb);
show(rb, qHome, "Frames", "off", "PreservePlot", false);
view(3);
axis equal
drawnow

% Move end-effector to a target pose using inverse kinematics
targetPose = trvec2tform([0.4, 0, 0.6]) * axang2tform([0 1 0 pi]);
ik = inverseKinematics("RigidBodyTree", rb);
qTarget = ik("EndEffector_Link", targetPose, [1 1 1 1 1 1], qHome);

% Animate from home to target
nSteps = 300;
delta = atan2(sin(qTarget - qHome), cos(qTarget - qHome));
qTraj = qHome + linspace(0, 1, nSteps).' * delta;

for i = 1:nSteps
    show(rb, qTraj(i, :), "Frames", "off", "PreservePlot", false, FastUpdate=true);
    view(3);
    axis equal
    drawnow limitrate
end
