"""One movable exact token landmark; share the engine's two existing snapshots."""
def common(left,right):
    # A hint for future calls only. It never authorizes prefix reuse.
    limit=min(len(left),len(right));i=0
    while i+256<=limit and left[i:i+256]==right[i:i+256]:i+=256
    while i<limit and left[i]==right[i]:i+=1
    return i

def place(prompt,boundary,prior):
    """Choose a single internal savepoint alongside the final input.

    A long raw completion lacks a message landmark. A chat can also end in
    a document and a short changing question. Use a measured repeated span
    rounded down to the native microtile, or reserve a flexible final eighth.
    This is a performance heuristic, never approximate reuse of model state.
    """
    n=len(prompt)
    if not 0<=boundary<=n:raise ValueError('invalid message boundary')
    if n-boundary<512:return boundary
    if prior is not None:
        old=prior[0]
        prefix=common(prompt,old)
        if prefix<n and prefix<len(old):
            if prefix<boundary+128:return boundary
            return max(boundary,prefix//4*4)
        if prefix==n:return boundary
    tail=max(64,min(1024,(n-boundary)//8))
    return max(boundary,(n-tail)//4*4)