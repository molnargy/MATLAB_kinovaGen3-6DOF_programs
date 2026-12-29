%into console
cd("G:\kinova project")

system("git add .")
system('git commit -m "commit"')
system("git push")
%%%%%%%%for undoing pushes
system('git revert HEAD');
system('git push');
%%%%%%%%%%%% only one file:
system("git add ai/run_robot_ml.m")

%%%%

cd("G:\kinova project")

writelines("# MATLAB_kinovaGen3-6DOF_programs", "README.md")

repo = gitinit(pwd);
add(repo, "README.md");
commit(repo, message="first commit");

system("git branch -M main");
addRemote(repo, "https://github.com/molnargy/MATLAB_kinovaGen3-6DOF_programs.git", Name="origin");
system("git push -u origin main");
