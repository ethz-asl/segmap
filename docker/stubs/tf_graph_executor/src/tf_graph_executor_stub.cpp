// Replication stub: TensorFlow is not built (SegMap CNN descriptors are out of scope).
#include <cstdio>
#include <cstdlib>
#include "tf_graph_executor/tf_graph_executor.hpp"

namespace tf_graph_executor {
static void no_tf() {
  std::fprintf(stderr, "[tf_graph_executor stub] TensorFlow support was not built in this image "
                       "(CNN descriptors disabled). Use descriptor_types: [\"EigenvalueBased\"].\n");
  std::abort();
}
TensorflowGraphExecutor::TensorflowGraphExecutor(const std::string&) { no_tf(); }
TensorflowGraphExecutor::~TensorflowGraphExecutor() {}
void TensorflowGraphExecutor::loadCheckpoint(const std::string&) { no_tf(); }
std::vector<float> TensorflowGraphExecutor::executeGraph(const std::vector<float>&, const std::string&,
                                                         const std::string&) const { no_tf(); return {}; }
std::vector<std::vector<float> > TensorflowGraphExecutor::batchExecuteGraph(
    const std::vector<std::vector<float> >&, const std::string&, const std::string&) const { no_tf(); return {}; }
std::vector<std::vector<float> > TensorflowGraphExecutor::batchExecuteGraph(
    const std::vector<Array3D>&, const std::string&, const std::string&) const { no_tf(); return {}; }
void TensorflowGraphExecutor::batchFullForwardPass(
    const std::vector<Array3D>&, const std::string&, const std::vector<std::vector<float> >&,
    const std::string&, const std::string&, const std::string&,
    std::vector<std::vector<float> >&, std::vector<Array3D>&) const { no_tf(); }
}  // namespace tf_graph_executor
