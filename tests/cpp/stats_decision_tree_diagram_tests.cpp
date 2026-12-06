#include <gtest/gtest.h>
#include <datamunge/stats/decision_tree_classifier.hpp>
#include <datamunge/datasets/datasets.hpp>
#include <datamunge/stats/decision_tree_regressor.hpp>
#include <datamunge/algorithms/decision_tree_diagram.hpp>
#include <datamunge/plot/tree_diagram.hpp>

using datamunge::stats::DecisionTreeClassifier;
namespace {
datamunge::dstruct::DataFrame tiny() {
    datamunge::dstruct::DataFrame data;
    data.add_column("x",std::vector<double>{1,2,3,4,5,6});
    data.add_column("label",std::vector<std::string>{"A","A","A","B","B","B"});
    return data;
}
}
TEST(DecisionTreeDiagram, ActualTinySplitAndCompleteNodeBudget) {
    const DecisionTreeClassifier model(tiny(),"label ~ x",{.max_depth=1});
    const auto prediction=model.fitted_classes();
    EXPECT_THROW((void)model.plot_tree(2),std::length_error);
    const auto svg=model.plot_tree(3).to_svg();
    EXPECT_EQ(svg,model.plot_tree(0).to_svg());
    EXPECT_NE(svg.find("≤ 3.5"),std::string::npos);
    EXPECT_NE(svg.find("&gt; 3.5"),std::string::npos);
    EXPECT_NE(svg.find("n = 6 · Gini 0.500"),std::string::npos);
    EXPECT_NE(svg.find("n = 3 · Gini 0.000"),std::string::npos);
    EXPECT_EQ(model.fitted_classes(),prediction);
    EXPECT_EQ(model.node_count(),3);
}
TEST(DecisionTreeDiagram, IrisDiagramOwnsActualModelWithoutRefitting) {
    const DecisionTreeClassifier model(datamunge::datasets::iris(),"Species ~ .",{.max_depth=3});
    const auto before=model.summary();
    const auto picture=model.plot_tree();
    const auto svg=picture.to_svg();
    EXPECT_NE(svg.find("Petal.Length"),std::string::npos);
    EXPECT_NE(svg.find("2.45"),std::string::npos);
    EXPECT_NE(svg.find("Petal.Width"),std::string::npos);
    EXPECT_NE(svg.find("n = 150 · Gini 0.667"),std::string::npos);
    EXPECT_NE(svg.find("setosa"),std::string::npos);
    EXPECT_EQ(model.summary(),before);
    EXPECT_EQ(model.node_count(),9);
    EXPECT_THROW((void)model.plot_tree(8),std::length_error);
    auto owned=[] {return DecisionTreeClassifier(tiny(),"label ~ x").plot_tree();}();
    EXPECT_NE(owned.to_svg().find("≤ 3.5"),std::string::npos);
}
TEST(DecisionTreeDiagram, EntropyAndEscapedClassLabels) {
    auto data=tiny();
    data=datamunge::dstruct::DataFrame{};
    data.add_column("x",std::vector<double>{1,2,3,4});
    data.add_column("label",std::vector<std::string>{"<A>","<A>","B & C","B & C"});
    const DecisionTreeClassifier model(data,"label ~ x",{.criterion=datamunge::stats::SplitCriterion::Entropy});
    const auto svg=model.plot_tree().to_svg();
    EXPECT_NE(svg.find("entropy 1.000"),std::string::npos);
    EXPECT_NE(svg.find("&lt;A&gt;"),std::string::npos);
    EXPECT_NE(svg.find("B &amp; C"),std::string::npos);
    EXPECT_EQ(svg.find("<A>"),std::string::npos);
}
TEST(DecisionTreeDiagram, UnsplitMixedRootAndDeepTreeAreBothComplete) {
    auto data=tiny();
    const DecisionTreeClassifier root(data,"label ~ x",{.min_samples_split=100});
    EXPECT_EQ(root.node_count(),1);
    const auto svg=root.plot_tree(1).to_svg();
    EXPECT_NE(svg.find("n = 6 · Gini 0.500"),std::string::npos);
    const DecisionTreeClassifier full(datamunge::datasets::iris(),"Species ~ .",{.max_depth=30});
    EXPECT_EQ(full.node_count(),17);
    EXPECT_NO_THROW(full.plot_tree(17).to_svg());
    EXPECT_THROW((void)full.plot_tree(16),std::length_error);
}

TEST(DecisionTreeDiagram, GenericLayoutValidatesStructure) {
    namespace g=datamunge::graphics;
    std::vector<g::TreeDiagramNode> t(3);
    t[0]={.heading="x",.children={1,2},.branch_labels={"yes","no"},.shares={1,1}};
    t[1]={.heading="A",.shares={1,0}};
    t[2]={.heading="B",.shares={0,1}};
    const auto svg=g::tree_diagram(t,{.title="T",.legend={"A","B"}}).to_svg();
    EXPECT_NE(svg.find(">yes<"),std::string::npos);
    EXPECT_EQ(svg,g::tree_diagram(t,{.title="T",.legend={"A","B"}}).to_svg());
    auto bad=t; bad[2].children={1};
    EXPECT_THROW(g::tree_diagram(bad),std::invalid_argument);  // node 1 has two parents
    bad=t; bad[0].children={1};
    EXPECT_THROW(g::tree_diagram(bad),std::invalid_argument);  // labels do not match, node 2 unreachable
    bad=t; bad[0].branch_labels.clear(); bad[0].children={1};
    EXPECT_THROW(g::tree_diagram(bad),std::invalid_argument);  // node 2 unreachable
    bad=t; bad[1].shares={-1,2};
    EXPECT_THROW(g::tree_diagram(bad),std::invalid_argument);
    EXPECT_THROW(g::tree_diagram(t,{.max_nodes=2}),std::length_error);
    EXPECT_THROW(g::tree_diagram({}),std::invalid_argument);
    EXPECT_EQ(g::tree_diagram_number(2.45),"2.45");
    EXPECT_EQ(g::tree_diagram_number(1.529433),"1.529");
    EXPECT_EQ(g::tree_diagram_number(-0.0),"0");
    EXPECT_EQ(g::tree_diagram_number(150),"150");
    EXPECT_EQ(g::tint({0,100,255},0.5).g,178);
}
TEST(DecisionTreeDiagram, RegressionTreeShowsLeafMeans) {
    datamunge::dstruct::DataFrame data;
    data.add_column("x",std::vector<double>{1,2,3,4,5,6});
    data.add_column("y",std::vector<double>{1,1,1,5,5,5});
    const datamunge::stats::DecisionTreeRegressor model(data,"y ~ x",{.max_depth=1});
    const auto svg=model.plot_tree().to_svg();
    EXPECT_NE(svg.find("≤ 3.5"),std::string::npos);
    EXPECT_NE(svg.find("mean 3"),std::string::npos);
    EXPECT_NE(svg.find("predict 1"),std::string::npos);
    EXPECT_NE(svg.find("predict 5"),std::string::npos);
    EXPECT_NE(svg.find("n = 6 · MSE 4"),std::string::npos);
    EXPECT_THROW((void)model.plot_tree(2),std::length_error);
}
TEST(DecisionTreeDiagram, Id3AndC45TreesWithRoutedCounts) {
    namespace a=datamunge::algorithms;
    // ID3: feature 0 has categories 0, 1, 2; class equals (category == 1).
    const std::vector<std::vector<int>> x{{0},{1},{2},{0},{1},{2}};
    const std::vector<int> y{0,1,0,0,1,0};
    const auto id3=a::id3_train(x,y);
    std::vector<std::vector<double>> rows;
    for (const auto& r:x) rows.push_back({static_cast<double>(r[0])});
    const auto svg=a::plot_decision_tree(id3,{.feature_names={"colour"},.class_names={"no","yes"},
        .value_names={{"red","green","blue"}},.rows=rows,.labels=y}).to_svg();
    for (const char* s:{"colour?",">red<",">green<",">blue<","n = 6 · H 0.918","n = 2 · H 0.000"})
        EXPECT_NE(svg.find(s),std::string::npos) << s;
    // Without names or data, integer codes are used.
    const auto bare=a::plot_decision_tree(id3).to_svg();
    EXPECT_NE(bare.find("x0?"),std::string::npos);
    // C4.5 thresholds.
    const auto c45=a::c45_train({{1},{2},{3},{4}},{0,0,1,1});
    const auto c=a::plot_decision_tree(c45,{.feature_names={"x"},.class_names={"A","B"},
        .rows={{1},{2},{3},{4}},.labels={0,0,1,1}}).to_svg();
    EXPECT_NE(c.find("≤ 2.5"),std::string::npos);
    EXPECT_NE(c.find("n = 4 · H 1.000"),std::string::npos);
    EXPECT_THROW(a::plot_decision_tree(a::DecisionTree{}),std::invalid_argument);
    EXPECT_THROW(a::plot_decision_tree(c45,{.feature_names={}, .rows={{1}},.labels={}}),std::invalid_argument);
    EXPECT_THROW(a::plot_decision_tree(c45,{.max_nodes=2}),std::length_error);
}
