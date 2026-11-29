"""Model figures through the Python binding: uniform names and diagnostic panels."""


def test_regressor_diagnostics_and_uniform_names():
    from pydatamunge import datamunge

    df = datamunge.DataFrame()
    df.add_numeric_column("x", datamunge.DVector([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]))
    df.add_numeric_column("y", datamunge.DVector([2.9, 5.2, 6.8, 9.1, 11.2, 12.7, 15.1, 17.0]))
    model = datamunge.LM(df, "y ~ x")
    panel = model.plot_diagnostics()
    assert panel.panel_count() == 4
    assert model.plot_residuals().to_svg() == model.plot_residuals_vs_fitted().to_svg()


def test_classifier_diagnostics_and_importance():
    from pydatamunge import datamunge

    iris = datamunge.data.iris()
    tree = datamunge.DecisionTreeClassifier(iris, "Species ~ .", 3)
    panel = tree.plot_diagnostics()
    assert panel.panel_count() == 2
    assert panel.panel(0).title_text() == "Training confusion matrix"
    assert "<svg" in tree.plot_importance().to_svg()
