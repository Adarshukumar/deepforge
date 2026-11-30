"""NLP metrics. Owner: Adarsh Kumar."""
def bleu(pred_tokens, ref_tokens, n=4):
    from collections import Counter
    def ngrams(tokens, n): return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))
    precisions = []
    for i in range(1, n+1):
        pred_ng, ref_ng = ngrams(pred_tokens, i), ngrams(ref_tokens, i)
        overlap = sum((pred_ng & ref_ng).values()); precisions.append(overlap/max(1, sum(pred_ng.values())))
    import math; return math.exp(sum(math.log(p+1e-9) for p in precisions)/n)
def rouge_l(pred, ref):
    # LCS-based ROUGE-L
    m, n = len(pred), len(ref); dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(m):
        for j in range(n):
            dp[i+1][j+1] = dp[i][j]+1 if pred[i]==ref[j] else max(dp[i+1][j], dp[i][j+1])
    lcs = dp[m][n]; p = lcs/max(1,m); r = lcs/max(1,n)
    return 2*p*r/(p+r+1e-9)
