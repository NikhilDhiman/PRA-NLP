from collections import Counter

def vote(answers):
    if len(answers)!=3 or any(x not in (None,'A','B','C','D') for x in answers):
        raise ValueError('expected three A-D answers or abstentions')
    counts=Counter(x for x in answers if x is not None)
    maximum=max(counts.values(),default=0)
    tied={k for k,v in counts.items() if v==maximum}
    choice=next((x for x in answers if x in tied),None)
    return choice,dict(counts),len(tied)>1,maximum
