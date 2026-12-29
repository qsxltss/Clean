def classification_metrics(task, predictions, labels):
    from sklearn.metrics import accuracy_score, f1_score

    scores = {"accuracy": accuracy_score(labels, predictions)}
    if task == "qqp":
        scores["f1"] = f1_score(labels, predictions, zero_division=0)
    return scores
