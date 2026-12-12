import pandas as pd
import pytest
from sklearn.base import clone

from spam_detector import train_spam_classifier as t


@pytest.fixture(autouse=True)
def single_process(monkeypatch):
    monkeypatch.setattr(t, 'N_JOBS', 1)


def make_data():
    """40 ham groups and 20 spam groups. Every group has a unique token and appears 2-3 times."""
    texts, labels = [], []
    for i in range(40):
        for _ in range(2 + i % 2):
            texts.append(f"lunch tomorrow hamtoken{i}")
            labels.append(0)
    for i in range(20):
        for _ in range(2):
            texts.append(f"free prize now spamtoken{i}")
            labels.append(1)
    texts = pd.Series(texts)
    y = pd.Series(labels)
    groups = pd.factorize(texts)[0]
    return texts, y, groups


def test_cv_choices_are_exactly_the_supported_options():
    assert t.CV_CHOICES == ['4', '5', '10', '20', 'loo']


@pytest.mark.parametrize('cv', ['4', '5', '10', '20'])
def test_kfold_never_splits_duplicate_messages_across_train_and_test(cv):
    texts, y, groups = make_data()
    splitter = t.build_splitter(cv)
    folds = list(splitter.split(texts, y, groups))
    assert len(folds) == int(cv)
    for train, test in folds:
        assert not set(groups[train]) & set(groups[test])


def test_loocv_holds_out_one_group_at_a_time():
    texts, y, groups = make_data()
    splitter = t.build_splitter('loo')
    folds = list(splitter.split(texts, y, groups))
    assert len(folds) == len(set(groups))
    for train, test in folds:
        assert len(set(groups[test])) == 1
        assert not set(groups[train]) & set(groups[test])


@pytest.mark.parametrize('cv', ['4', 'loo'])
def test_tfidf_is_fit_only_on_each_folds_training_rows(cv):
    texts, y, groups = make_data()
    splitter = t.build_splitter(cv)
    pipeline = t.build_pipeline('Naive Bayes')
    for i, (train, test) in enumerate(splitter.split(texts, y, groups)):
        if cv == 'loo' and i >= 8:
            break
        fold_pipeline = clone(pipeline).fit(texts.iloc[train], y.iloc[train])
        vocabulary = fold_pipeline.named_steps['tfidf'].vocabulary_
        for text in texts.iloc[test]:
            test_only_token = text.split()[-1]
            assert test_only_token not in vocabulary


def test_kfold_result_has_mean_and_std_for_all_metrics():
    texts, y, groups = make_data()
    result = t.cross_validate_model('Naive Bayes', texts, y, groups, '4')
    assert set(result['mean']) == {'accuracy', 'precision', 'recall', 'f1'}
    assert set(result['std']) == set(result['mean'])
    assert all(0.0 <= value <= 1.0 for value in result['mean'].values())
    assert result['confusion_matrix'] is None


def test_loocv_pools_predictions_into_one_confusion_matrix():
    texts, y, groups = make_data()
    result = t.cross_validate_model('Naive Bayes', texts, y, groups, 'loo')
    assert result['std'] is None
    assert result['confusion_matrix'].shape == (2, 2)
    assert result['confusion_matrix'].sum() == len(y)


def test_more_folds_than_message_groups_is_rejected():
    texts = pd.Series(['free prize', 'free prize', 'see you soon', 'see you soon'])
    y = pd.Series([1, 1, 0, 0])
    groups = pd.factorize(texts)[0]
    with pytest.raises(ValueError):
        t.cross_validate_model('Naive Bayes', texts, y, groups, '4')


def test_loocv_skips_models_that_would_take_hours():
    loo_models = t.models_for_cv('loo')
    assert 'Random Forest' not in loo_models
    assert 'XGBoost' not in loo_models
    assert 'SVM' in loo_models
    assert t.models_for_cv('5') == list(t.MODELS)
