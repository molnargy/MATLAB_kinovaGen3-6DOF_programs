function download_kortex_meshes(simRoot)
    arguments
        simRoot (1,1) string = "G:\kinova project\ai\robot_simulation"
    end

    dest = fullfile(simRoot, "arms", "gen3", "6dof", "meshes");
    if ~exist(dest, "dir")
        mkdir(dest);
    end

    baseUrl = "https://raw.githubusercontent.com/Kinovarobotics/ros_kortex/noetic-devel/kortex_description/arms/gen3/6dof/meshes";
    files = [
        "base_link.STL"
        "shoulder_link.STL"
        "bicep_link.STL"
        "forearm_link.STL"
        "spherical_wrist_1_link.STL"
        "spherical_wrist_2_link.STL"
        "bracelet_with_vision_link.STL"
    ];

    for k = 1:numel(files)
        url = baseUrl + "/" + files(k);
        outFile = fullfile(dest, files(k));
        fprintf("Downloading %s...\n", files(k));
        websave(outFile, url);
    end
end
