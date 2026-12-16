# System PCL 1.8.1 (libpcl-dev, Ubuntu 18.04) instead of pcl_catkin's source build of PCL 1.8.0.
find_package(PCL 1.8 REQUIRED)
list(APPEND pcl_catkin_INCLUDE_DIRS ${PCL_INCLUDE_DIRS})
list(APPEND pcl_catkin_LIBRARIES ${PCL_LIBRARIES})
add_definitions(${PCL_DEFINITIONS})
