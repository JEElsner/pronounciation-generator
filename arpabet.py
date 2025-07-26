from typing import List

import json

with open('./data/arpabet-to-respelling.json', mode='r') as f:
    respelling = json.load(f)

with open('./data/arpabet-to-ipa.json', mode='r') as f:
    ipa = json.load(f)
    
def separate_stress(seq: List[str]) -> List[str]:
    result = list()

    for token in seq:
        if token[-1].isdigit():
            result.append(token[:-1])
            result.append(token[-1])
        else:
            result.append(token)

    return result
    
def join_stress(seq: List[str]) -> List[str]:
    result = list()

    for token in seq:
        if token.isdigit():
            result[-1] += token
        else:
            result.append(token)

    return result

def to_respelling(seq: List[str], stress_no=False) -> List[str]:
    res = list()

    for s in seq:
        if s[-1].isdigit():
            if int(s[-1]) >= 1:
                res.append(respelling[s[:-1]].upper())
            else:
                res.append(respelling[s[:-1]])
                
            if stress_no:
                res[-1] += f"({s[-1]})"
        else:
            res.append(respelling[s])

    return res

def to_ipa(seq: List[str], slashes=True) -> str:
    res = ""

    for s in seq:
        if s[-1].isdigit():
            if int(s[-1]) in [1, 2]:
                res += ipa[s[-1]]
                
            res += ipa[s[:-1]]
        else:
            res += ipa[s]

    if slashes:
        return f"/{res}/"
    else:
        return res