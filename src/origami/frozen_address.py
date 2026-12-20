def address(rows, q):
    """Follow only pointer edges. Do not inspect the values of terminal facts."""
    latest={u:i for i,(u,_,_) in enumerate(rows)}
    seen=set()
    node,terminal=q
    while node not in seen:
        seen.add(node)
        i=latest[node]
        if rows[i][1]==terminal:
            return (node,terminal),i
        node=rows[i][2]
    raise ValueError('cyclic record')
