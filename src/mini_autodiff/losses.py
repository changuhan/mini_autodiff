def softmax(logits):
    """Turn a list of logits (raw scores, as Values) into probabilities that sum to 1.

    The largest logit is subtracted first. This does not change the result,
    but it keeps exp() from overflowing when logits are large.
    """
    if not logits:
        raise ValueError("softmax() requires at least one logit")

    # A plain float, so the shift is a constant and not part of the graph.
    shift = float(max(z.data for z in logits))
    exps = [(z - shift).exp() for z in logits]

    # Start the sum from exps[0] instead of 0, so no extra Value(0) node is created.
    denom = sum(exps[1:], exps[0])

    return [e / denom for e in exps]


def nll_loss(probs, target_index):
    """Negative log-likelihood of the probability assigned to the correct class."""
    return -probs[target_index].log()
