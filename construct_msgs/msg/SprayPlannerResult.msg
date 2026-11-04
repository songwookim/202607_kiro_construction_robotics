# SprayPlanResult.msg
bool success
uint16 error_code
string error_message

# 각 점의 TCP 자세·도달 시간·속도·가속도
moveit_msgs/CartesianTrajectory trajectory

# points[i] → points[i+1] 구간의 분사 여부
bool[] spray_on_segment