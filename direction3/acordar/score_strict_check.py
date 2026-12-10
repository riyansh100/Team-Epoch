"""Compare Haiku --strict labels on the 95 reviewed rows with Claude's review labels."""
import sys
import pandas as pd
d = pd.read_csv(sys.argv[1], dtype=str).fillna("")
agree = (d.is_hard_negative.str.lower() == d.claude_is_hard_negative).mean()
tp = ((d.is_hard_negative.str.lower() == "yes") & (d.claude_is_hard_negative == "yes")).sum()
print(f"rows {len(d)}  yes/no agreement {agree:.2f}  haiku-strict yes {(d.is_hard_negative.str.lower()=='yes').sum()}  "
      f"review yes {(d.claude_is_hard_negative=='yes').sum()}  both yes {tp}")
print(pd.crosstab(d.claude_is_hard_negative, d.is_hard_negative.str.lower(), rownames=["review"], colnames=["haiku_strict"]))
