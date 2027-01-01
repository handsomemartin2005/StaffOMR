from staff_query_data import locate


def spans(gray):
    lines=locate(255-gray)
    if len(lines)<2 or len(lines)%2: return [(0,gray.shape[0])]
    cuts=[0]+[round((lines[i][-1]+lines[i+1][0])/2) for i in range(1,len(lines)-1,2)]+[gray.shape[0]]
    return list(zip(cuts,cuts[1:]))
