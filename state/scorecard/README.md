# How is it doing?

- **The team:** After GW18, the team is **159 points ahead** of the average manager (1,133 to 974).
- **Proven so far:** The team's lead over the average manager looks like more than luck. None of the bot's decisions is proven good or bad yet.
- **What to watch:** Captain against the planner's captain is the closest to an answer: +10 over 16 weeks, which could still be luck.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="points-dark.svg">
  <img alt="Running total: after GW18 the team is 159 points ahead of the average manager" src="points-light.svg">
</picture>

## Was it the team as advised?

Not always. This is where it differed:

- Different players: GW1, GW4 and GW18
- A different eleven: GW7, GW11 and GW17
- A different captain: GW6 and GW14
- A different vice-captain: GW1 and GW16
- The bench in another order: GW6, GW8 and GW12 to GW14

Since GW6, the team has scored 765 points (+90 against the average). The advised team would have scored 775 (+100): 10 more.

The decisions below are the bot's advice, whatever was entered.

## Are its decisions any good?

Each decision is scored against a simple alternative. Above zero means the bot's choice did better.

| Decision | Compared with | Total so far | A week (likely range) | Weeks the score differed | Proven? |
| --- | --- | --- | --- | --- | --- |
| The team | the average manager | +159 | +8.8 (+1.6 to +16.1) | 15 of 18 | **Yes, better** |
| Transfers | making none | +14 | +1.6 (−3.4 to +6.5) | 5 of 9 | Not proven either way |
| Captain | the priciest attacker in the squad | +13 | +0.8 (−0.8 to +2.4) | 4 of 17 | Not proven either way |
| Captain | the planner's captain | +10 | +0.6 (−0.7 to +1.9) | 2 of 16 | Not proven either way |
| The gaffer's changes | the planner left alone | 0 | 0.0 (−1.5 to +1.5) | 4 of 12 | Not proven either way |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="decisions-dark.svg">
  <img alt="Each decision's weekly difference with its likely range: Transfers against making none +1.6; Captain against the priciest attacker in the squad +0.8; Captain against the planner's captain +0.6; The gaffer's changes against the planner left alone 0.0" src="decisions-light.svg">
</picture>

**The likely range** is where the true weekly difference probably sits: if it includes zero, this could be luck. A decision is called proven only when the whole range is on one side of zero and there are at least 8 weeks. (It is a 99% range. "Leaning" means that a 95% range would leave zero out and this one doesn't.)

**A "yes" can still be wrong.** This page checks 8 comparisons every week, so luck gets many chances. If nothing here made any real difference, there would still be about a 31% chance of at least one false "yes" by GW24, and 39% by GW38. The true chance is lower, because some comparisons overlap.

**The planner** is the maths that picks a plan. **The gaffer** is the Claude agent that reads the news and may change it.

**About transfers:** 7 of the 9 weeks had a transfer. Two things pull this number in opposite directions. One week undersells a transfer, since a player is bought for several. But making none would have kept a free transfer, which the bot itself values at 1.1 to 2 points, and that isn't taken off.

## Chips

What each chip the bot advised added that week. Each is played once or twice a season, so there is no verdict.

| Chip | Week | Points added | Compared with |
| --- | --- | --- | --- |
| Bench Boost | GW8 | +5 | the same team without the chip |
| Free Hit | GW15 | −18 | the usual squad that week |
| Triple Captain | GW16 | +13 | the same team without the chip |
| Wildcard | GW17 | – | one week can't judge it |

## More detail

### Projected points

Over 11 weeks the advised elevens were projected 583 points and scored 514: −6.2 a week, likely range −16.1 to +3.6. Not proven either way. With automatic substitutes they scored 531 (−4.7 a week). No captain is counted.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="eleven-dark.svg">
  <img alt="The advised eleven, projected and scored, by week" src="eleven-light.svg">
</picture>

Across every player projected, not just the eleven, the projections are 0.08 points a player too low on average. **How well they rank the players** (1 is perfect, 0 is no better than chance): 0.58 for everyone, but 0.27 among those who played. Much of the first number is knowing who won't play.

FPL's own forecast ranks the same players at 0.55, and the bot's at 0.61, over 3 weeks.

### Minutes calls

The gaffer can say how long a player will be on the pitch. Over 89 calls, the gaffer was out by 15.1 minutes on average; saying 90 every time would have been out by 14.6.

On the 10 calls where the model's own minutes were saved, the gaffer was out by 17.8 and the model by 17.1.

**When the gaffer changed the model's number.** Some calls only agree with the model, so the ones that changed it are shown apart. This starts in GW16, the first week the model's own minutes were saved.

| What the gaffer did | Calls | Gaffer out by | Model out by | Gaffer, big misses count more | Model, big misses count more |
| --- | --- | --- | --- | --- | --- |
| Changed it by 5 minutes or more | 4 | 28.0 | 26.8 | 41.5 | 36.1 |
| Left it about the same | 6 | 11.0 | 10.6 | 14.7 | 14.0 |
| All of them | 10 | 17.8 | 17.1 | 28.6 | 25.3 |

All in minutes, and lower is better. **Big misses count more** in the last two columns: a player expected to start who never comes on hurts a team more than several taken off a little early. (It is the root mean square.)

It is too early to read much into this: 3 weeks so far, and nothing on this page is called proven before 8. The split gets no verdict of its own.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="minutes-dark.svg">
  <img alt="How far out the minutes calls were, by week" src="minutes-light.svg">
</picture>

### Every week

| Week | Team | Average | Advised team | Transfers | Captain v priciest | Captain v planner | Gaffer v planner |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GW1 | 46 | 50 | – | – | – | – | – |
| GW2 | 116 | 81 | – | – | 0 | +4 | – |
| GW3 | 58 | 51 | – | – | 0 | 0 | – |
| GW4 | 88 | 69 | – | – | 0 | 0 | – |
| GW5 | 60 | 48 | – | – | 0 | 0 | – |
| GW6 | 58 | 58 | 60 | – | +2 | 0 | +1 |
| GW7 | 78 | 59 | 85 | – | 0 | 0 | 0 |
| GW8 | 52 | 45 | 52 | +2 | 0 | 0 | 0 |
| GW9 | 39 | 47 | 39 | 0 | 0 | 0 | 0 |
| GW10 | 66 | 55 | 66 | +6 | 0 | 0 | −2 |
| GW11 | 35 | 35 | 43 | 0 | 0 | 0 | 0 |
| GW12 | 52 | 46 | 50 | 0 | −2 | 0 | −3 |
| GW13 | 54 | 43 | 50 | +5 | 0 | 0 | 0 |
| GW14 | 61 | 48 | 68 | 0 | +7 | – | – |
| GW15 | 60 | 55 | 60 | – | 0 | 0 | 0 |
| GW16 | 92 | 68 | 92 | +8 | 0 | 0 | 0 |
| GW17 | 60 | 60 | 57 | – | 0 | 0 | 0 |
| GW18 | 58 | 56 | 53 | −7 | +6 | +6 | +4 |

| Week | Eleven projected | Eleven scored | Minutes calls | Out by, on average |
| --- | --- | --- | --- | --- |
| GW2 | – | – | 12 | 4 |
| GW4 | – | – | 2 | 22 |
| GW5 | – | – | 2 | 22 |
| GW6 | – | – | 2 | 28 |
| GW7 | – | – | 4 | 8 |
| GW8 | 52 | 30 | 6 | 13 |
| GW9 | 48 | 31 | 9 | 24 |
| GW10 | 52 | 64 | 6 | 21 |
| GW11 | 52 | 41 | 9 | 8 |
| GW12 | 53 | 42 | 7 | 18 |
| GW13 | 50 | 41 | 7 | 25 |
| GW14 | 53 | 55 | 5 | 6 |
| GW15 | 56 | 54 | 8 | 14 |
| GW16 | 57 | 66 | 4 | 28 |
| GW17 | 55 | 45 | 3 | 11 |
| GW18 | 53 | 45 | 3 | 10 |

**Weeks left out, and why**

- Transfers against making none: GW1 (the bot drafted a squad of its own that week); GW2 to GW7 (the projections weren't saved); GW15 (a Free Hit isn't a transfer); GW17 (a Wildcard isn't a transfer).
- Captain against the priciest attacker in the squad: GW1 (the bot drafted a squad of its own that week).
- Captain against the planner's captain: GW1 (the bot drafted a squad of its own that week); GW14 (only one of the two changed the whole squad with a chip).
- The gaffer's changes against the planner left alone: GW1 (the bot drafted a squad of its own that week); GW2 to GW5 (the bench wasn't recorded yet); GW14 (only one of the two changed the whole squad with a chip).
- The eleven against its projected points: GW1 to GW7 (the projections weren't saved).
- Minutes calls against saying 90 for everyone: GW1 and GW3 (no minutes calls).
- Minutes calls against the model's own minutes: GW1 and GW3 (no minutes calls); GW2 and GW4 to GW15 (the model's own minutes weren't recorded).

### How it is worked out

Each finished week's scores are set once, when its points are final. Both sides of every comparison start from the same squad and get the game's automatic substitutions. Everything set against the result was saved before the deadline. A week that can't be compared fairly is left out and listed above, never guessed.

This page only looks back. Nothing on it is fed into the next decision.
