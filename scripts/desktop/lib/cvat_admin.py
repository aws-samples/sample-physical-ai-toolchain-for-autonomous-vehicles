"""Make CVAT's admin pai-admin and set its password from stdin, never from argv (manage.py shell -c).

PAI_CVAT_FRESH=1 also deletes pai-admin's API tokens and all sessions: a new password alone leaves the tokens
(docs/design/desktop-search-and-labels.md D10).
"""

import os
import sys

from django.apps import apps
from django.contrib.auth import get_user_model

USER = "pai-admin"
TOKEN_APPS = ("authtoken", "access_tokens")  # rest_framework.authtoken, cvat.apps.access_tokens

pw = sys.stdin.read().strip()
if len(pw) < 24:
    sys.exit("cvat_admin: no password on stdin")
User = get_user_model()
user, created = User.objects.get_or_create(username=USER)
user.is_staff = user.is_superuser = user.is_active = True
user.set_password(pw)
user.save()
tokens = sessions = 0
if os.environ.get("PAI_CVAT_FRESH") == "1":
    for label in TOKEN_APPS:
        try:
            config = apps.get_app_config(label)
        except LookupError:
            continue
        for model in config.get_models():
            for field in model._meta.concrete_fields:
                if getattr(field, "related_model", None) is User:
                    tokens += model.objects.filter(**{field.name: user}).delete()[0]
    if apps.is_installed("django.contrib.sessions"):
        from django.contrib.sessions.models import Session

        sessions = Session.objects.all().delete()[0]
print(f"{USER}: {'created' if created else 'updated'}; revoked {tokens} token(s) and {sessions} session(s)")
