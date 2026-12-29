urdfPath = "G:\kinova project\ai\robot_simulation\urdfs\GEN3-6DOF_VISION_URDF_ARM_V01.urdf";
assert(isfile(urdfPath), "URDF not found: %s", urdfPath);

searchRoots = [ ...
    "G:\kinova project\ai\robot_simulation"; ...
    "G:\kinova project\ai"; ...
    "G:\kinova project" ...
    ];

stlFiles = [];
matchedRoot = "";
for r = searchRoots(:).'
    hits = [dir(fullfile(r, "**", "*.stl")); dir(fullfile(r, "**", "*.STL"))];
    if ~isempty(hits)
        stlFiles = hits;
        matchedRoot = r;
        break;
    end
end

if ~isempty(stlFiles)
    fprintf("Found %d STL files under %s\n", numel(stlFiles), matchedRoot);
    txt = fileread(urdfPath);
    rootUrl = strrep(fullfile(matchedRoot, ""), "\", "/");
    if ~endsWith(rootUrl, "/"), rootUrl = rootUrl + "/"; end
    txtFixed = regexprep(txt, "package://kortex_description/", rootUrl);

    tmpUrdf = fullfile(tempdir, "gen3_6dof_vision_fixed.urdf");
    fid = fopen(tmpUrdf, "w"); fwrite(fid, txtFixed); fclose(fid);
    gen3_6dof = importrobot(tmpUrdf);
else
    warning("No STL files found under G:\\kinova project. Loading URDF kinematics/frames only.");
    gen3_6dof = importrobot(urdfPath);
end

gen3_6dof.DataFormat = "row";
disp(cellfun(@(b) numel(b.Visuals), gen3_6dof.Bodies));