from typing import List

import json

with open('./data/arpabet-to-respelling.json', mode='r') as f:
    lookup = json.load(f)

def translate(seq: List[str], stress_no=False) -> List[str]:
    res = list()

    for s in seq:
        if s[-1].isdigit():
            if int(s[-1]) >= 1:
                res.append(lookup[s[:-1]].upper())
            else:
                res.append(lookup[s[:-1]])
                
            if stress_no:
                res[-1] += f"({s[-1]})"
        else:
            res.append(lookup[s])

    return res