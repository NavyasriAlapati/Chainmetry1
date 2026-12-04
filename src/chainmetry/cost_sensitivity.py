"""Fixed-threshold diagnostic sensitivity; does not tune on test outcomes."""
import math


def evaluate(labels, probabilities, threshold, missed, false_alert, cap=0.4):
    y=list(labels); p=list(probabilities)
    if not y or len(y)!=len(p) or any(v not in (0,1) for v in y):
        raise ValueError('Aligned nonempty binary outcomes required')
    if any(not math.isfinite(v) or not 0<=v<=1 for v in p):
        raise ValueError('Invalid probabilities')
    if not all(math.isfinite(v) and v>=0 for v in (missed,false_alert)) or not 0<=threshold<=1 or not 0<=cap<=1:
        raise ValueError('Invalid costs, threshold or cap')
    flags=[v>=threshold for v in p]
    fn=sum(a==1 and not b for a,b in zip(y,flags)); fp=sum(a==0 and b for a,b in zip(y,flags))
    cost=fn*missed+fp*false_alert; all_cost=(len(y)-sum(y))*false_alert; none_cost=sum(y)*missed
    ref=min(all_cost,none_cost)
    return {'fn':fn,'fp':fp,'alerts':sum(flags),'alert_rate':sum(flags)/len(y),'chainmetry':cost,'alert_all':all_cost,'alert_none':none_cost,
            'reduction_pct':100*(ref-cost)/ref if ref else None,'within_cap':sum(flags)/len(y)<=cap,'alert_all_within_cap':cap>=1}


def scenarios(labels,probabilities,threshold,missed,false_alert,cap=0.4):
    y=list(labels); p=list(probabilities)
    return [{'missed':missed*a,'false_alert':false_alert*b,**evaluate(y,p,threshold,missed*a,false_alert*b,cap)}
            for a,b in [(0.5,1),(1,0.5),(1,1),(1,2),(2,1),(0.5,0.5),(2,2)]]
