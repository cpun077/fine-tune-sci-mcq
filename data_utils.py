def valid_choices(choices, n=4):
    if len(choices) != n: # n choices
        return False

    if not all(isinstance(c, str) and c.strip() for c in choices): # format/empty
        return False

    normalized = [c.strip().casefold() for c in choices]

    return len(set(normalized)) == n # dedupe