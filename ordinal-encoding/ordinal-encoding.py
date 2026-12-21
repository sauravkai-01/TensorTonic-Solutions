def ordinal_encoding(values, ordering):
    """
    Returns the ordinal index of every input value.
    """
    encoded = []
    for value in values:
        for position, category in enumerate(ordering):
            if category == value:
                encoded.append(position)
                break
    return encoded
