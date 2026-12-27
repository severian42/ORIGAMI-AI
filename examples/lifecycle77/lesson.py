"""Shipping language and reversals. Reuse all former teaching and development messages."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporal76.lesson import TRAIN as T, DEV as D, LABELS, TERMS, SCOPE
from origami.evolve.temporal76 import _profiles
from origami.evolve.lifecycle77 import _vocabulary, LifecycleIntent


def lesson(data, extra):
    profiles = list(_profiles(LABELS))
    names = _vocabulary(LABELS)
    result = {q: names[profiles.index(path)] for q, path in data.items()}
    for k, items in extra.items():
        for q in items.strip().splitlines():
            assert q not in result
            result[q] = LifecycleIntent(k)
    return result


TRAIN = lesson(
    T,
    dict(
        withdraw_first="""
Cancel the first exception.
Take back the earlier of my two special requests.
Withdraw my oldest temporary instruction.
Forget the first one-off request.
Undo the original exception, keep the newer one.
Cancel the earlier exception for this order.
Revoke the oldest shipping exception.
Drop the first of the temporary changes.
Please remove my initial exception.
The earlier one-off is cancelled.
I retract the first temporary request I made.
Disregard the older of the two exceptions.
I made two exceptions. Remove the first.
The first temporary override is a mistake. Delete it.
I no longer want the earliest special instruction.
Cancel my older one-off for today.
Keep the second exception and remove the first.
My first exception should be withdrawn.
""",
        withdraw_last="""
Cancel the last exception.
Take back the later of my two special requests.
Withdraw my newest temporary instruction.
Forget the second one-off request.
Undo the latest exception, keep the older one.
Cancel the later exception for this order.
Revoke the most recent shipping exception.
Drop the last of the temporary changes.
Please remove my latest exception.
The later one-off is cancelled.
I retract the last temporary request I made.
Disregard the newer of the two exceptions.
I made two exceptions. Remove the second.
The second temporary override is a mistake. Delete it.
I no longer want the newest special instruction.
Cancel my more recent one-off for today.
Keep the first exception and remove the second.
My last exception should be withdrawn.
""",
        withdraw_default="""
Cancel the change to my default.
Undo my last permanent change.
Please take back my updated preference.
Restore my previous default by cancelling my latest update.
Revoke my last standing instruction.
Cancel the permanent switch I requested.
Retract the latest change to my profile.
Undo the update to my saved destination.
Discard my new default setting.
The last permanent change was a mistake. Undo it.
Remove the latest standing order change.
Please reverse the change to my usual location.
Withdraw the scheduled update of my default.
Forget the new permanent preference.
Rescind the last update to my account settings.
Cancel the upcoming permanent change.
I withdraw my latest change of default.
Put back the prior default instead of the new one.
""",
        investigate="""
I can't tell which exception needs cancelling. Ask first.
Maybe remove a temporary request, but I'm uncertain.
Was it the first or second instruction? Wait.
Wait before you cancel my default change.
I want one exception cancelled but can't remember which.
Don't change anything until the conflict is resolved.
I think one of the permanent requests might be wrong.
These instructions contradict each other. Check again.
""",
    ),
)
DEV = lesson(
    D,
    dict(
        withdraw_first="""
Undo my earliest exception.
Withdraw the first of those temporary instructions.
Cancel the older one-off.
Please discard exception number one.
The earlier exception should be removed.
Drop the initial temporary override.
""",
        withdraw_last="""
Undo my most recent exception.
Withdraw the second of those temporary instructions.
Cancel the newer one-off.
Please discard exception number two.
The later exception should be removed.
Drop the latest temporary override.
""",
        withdraw_default="""
Undo my recent change of preference.
I retract the new permanent direction.
Withdraw that last change to my default.
Cancel the update of my saved choice.
Drop my scheduled permanent switch.
Restore the former default by revoking the update.
""",
        investigate="""
I am unsure which one to revoke.
Can you confirm the exceptions before I decide?
I may undo the change. Wait for approval.
""",
    ),
)
