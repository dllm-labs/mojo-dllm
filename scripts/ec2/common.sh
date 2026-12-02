# shellcheck shell=bash
# shellcheck disable=SC2034
# Shared settings and helpers for the EC2 parity run. Sourced by the other scripts, never run on its own.
#
# Every setting can be replaced from the environment:
#   EC2_REGION          us-east-2
#   EC2_TYPE            m7i.4xlarge   (16 vCPU, 64 GiB; peak RSS of one pass is 25.6 GiB, so 32 GiB classes are out)
#   EC2_DISK_GB         100           (model 17 GB + references 6.5 GB + outputs 4.3 GB + toolchains)
#   EC2_MAX_MINUTES     240           hard cap: the instance powers itself off, and terminates, after this long
#   EC2_GRACE_MINUTES   15            how long the instance keeps re-printing the result before it powers off
#   EC2_STATE_DIR       <here>/state  run records, the user-data that was sent, verified results
#   EC2_POLL_SECONDS    15            pause between polls (tests set 0)
#   EC2_START_POLLS     48            polls for the START marker after launch (48 x 15 s = 12 min)
#   EC2_TERM_POLLS      40            polls while waiting for the security group to be free (40 x 15 s)

EC2_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EC2_REGION="${EC2_REGION:-us-east-2}"
EC2_TYPE="${EC2_TYPE:-m7i.4xlarge}"
EC2_DISK_GB="${EC2_DISK_GB:-100}"
EC2_MAX_MINUTES="${EC2_MAX_MINUTES:-240}"
EC2_GRACE_MINUTES="${EC2_GRACE_MINUTES:-15}"
EC2_STATE_DIR="${EC2_STATE_DIR:-$EC2_HERE/state}"
EC2_POLL_SECONDS="${EC2_POLL_SECONDS:-15}"
EC2_START_POLLS="${EC2_START_POLLS:-48}"
EC2_TERM_POLLS="${EC2_TERM_POLLS:-40}"
EC2_REPO_URL="${EC2_REPO_URL:-https://github.com/dllm-labs/mojo-dllm.git}"
# A polling count of 0 or text would make the launcher terminate a healthy instance at once, or spin on the API.
for _v in EC2_POLL_SECONDS EC2_START_POLLS EC2_TERM_POLLS; do
    [[ ${!_v} =~ ^[0-9]+$ ]] || { printf 'common.sh: %s must be a whole number, got [%s]\n' "$_v" "${!_v:0:20}" >&2; exit 2; }
done
[ "$EC2_START_POLLS" -ge 1 ] && [ "$EC2_TERM_POLLS" -ge 1 ] || { echo "common.sh: EC2_START_POLLS and EC2_TERM_POLLS must be at least 1" >&2; exit 2; }
# On-demand price of the default type in us-east-2 (instances.vantage.sh, read 2026-11-27). Used only to print a cap.
EC2_DEFAULT_TYPE=m7i.4xlarge
EC2_DEFAULT_PRICE=0.8064
EC2_PRICE_PER_HOUR="${EC2_PRICE_PER_HOUR:-}"
EC2_PROJECT_KEY=Project
EC2_PROJECT_VALUE=mojo-dllm-cpu-parity
EC2_RUN_KEY=mojo-dllm-run
# Canonical's public AMI pointer for Ubuntu 24.04 (glibc 2.39; the toolchain is developed on Ubuntu).
EC2_AMI_PARAM=/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id
EC2_LIVE_STATES=pending,running,stopping,stopped,shutting-down

export AWS_PAGER=""
mkdir -p "$EC2_STATE_DIR" 2>/dev/null || true

say() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }
die() {
    say "!! $*" >&2
    exit 1
}
nap() { sleep "$EC2_POLL_SECONDS"; }

# ec2 <subcommand> ...: the aws CLI pinned to the region of this run.
ec2() { aws --region "$EC2_REGION" ec2 "$@"; }

# classify_dry_run "<combined stdout+stderr of a --dry-run call>"
# DryRunOperation = the call would have succeeded. UnauthorizedOperation = the identity may not do it.
# Anything else (a bad AMI id, expired credentials, a throttle, nothing at all) proves neither, so it is INCONCLUSIVE.
classify_dry_run() {
    case "$1" in
        *UnauthorizedOperation*) echo DENIED ;;
        *DryRunOperation*) echo ALLOWED ;;
        *) echo INCONCLUSIVE ;;
    esac
}

# Strict instance-id shape; the aws CLI prints "None" for an empty --query result.
clean_ids() {
    local x out=""
    for x in $1; do
        [ "$x" = None ] && continue
        out="$out $x"
    done
    printf '%s' "${out# }"
}

# live_ids <tag-key> <tag-value>: ids of instances with that tag in any state that still costs money.
# A failed call is an error, never an empty answer (a guard that cannot ask must not read as "nothing there").
live_ids() {
    local raw
    raw="$(ec2 describe-instances \
        --filters "Name=tag:$1,Values=$2" "Name=instance-state-name,Values=$EC2_LIVE_STATES" \
        --query 'Reservations[].Instances[].InstanceId' --output text 2>&1)" || {
        say "!! describe-instances failed: ${raw:0:300}" >&2
        return 1
    }
    clean_ids "$raw"
}

# tagged_volumes / tagged_groups <tag-key> <tag-value>
tagged_volumes() {
    local raw
    raw="$(ec2 describe-volumes --filters "Name=tag:$1,Values=$2" \
        --query 'Volumes[].VolumeId' --output text 2>&1)" || {
        say "!! describe-volumes failed: ${raw:0:300}" >&2
        return 1
    }
    clean_ids "$raw"
}
tagged_groups() {
    local raw
    raw="$(ec2 describe-security-groups --filters "Name=tag:$1,Values=$2" \
        --query 'SecurityGroups[].GroupId' --output text 2>&1)" || {
        say "!! describe-security-groups failed: ${raw:0:300}" >&2
        return 1
    }
    clean_ids "$raw"
}

# banner: which account and region every script is about to touch.
banner() {
    local acct
    acct="$(aws sts get-caller-identity --query Account --output text 2>&1)" ||
        die "no usable AWS credentials (sts get-caller-identity failed): ${acct:0:200}"
    [[ $acct =~ ^[0-9]{12}$ ]] || die "odd account id from sts: [${acct:0:60}]"
    CALLER_ACCOUNT="$acct"
    say "account $acct, region $EC2_REGION"
}

# check_account: refuse to act in an account other than the one the last launch recorded. Without it, credentials that
# expired and fell back to another profile see no instances and a sweep there prints "clean" about the wrong account.
check_account() {
    local want
    [ -s "$EC2_STATE_DIR/account" ] || return 0
    want="$(cat "$EC2_STATE_DIR/account")"
    [ "$want" = "$CALLER_ACCOUNT" ] ||
        die "these credentials are for account $CALLER_ACCOUNT, but the last launch was in $want. Nothing was done."
}

price_note() { # $1 = hours; prints the cost cap, or says the price is unknown
    local p="$EC2_PRICE_PER_HOUR"
    [ -z "$p" ] && [ "$EC2_TYPE" = "$EC2_DEFAULT_TYPE" ] && p="$EC2_DEFAULT_PRICE"
    if [ -z "$p" ]; then
        echo "price of $EC2_TYPE unknown here; set EC2_PRICE_PER_HOUR to print a cap"
    else
        awk -v h="$1" -v p="$p" -v t="$EC2_TYPE" 'BEGIN { printf "%s at $%.4f/h for at most %.2f h = at most $%.2f (compute only)\n", t, p, h, h * p }'
    fi
}

# ---------------------------------------------------------------- credentials
# creds_from_json: stdin is an sts JSON document; prints the three values, one per line, never the document.
creds_from_json() {
    python3 -I -c 'import json,sys; c=json.load(sys.stdin)["Credentials"]; print(c["AccessKeyId"]); print(c["SecretAccessKey"]); print(c["SessionToken"])'
}

# use_creds <sts json>: exports the credentials into THIS shell. Call it inside a subshell to scope it.
use_creds() {
    local parsed ak sk st
    parsed="$(creds_from_json <<<"$1")" || return 1
    { read -r ak; read -r sk; read -r st; } <<<"$parsed"
    [ -n "$ak" ] && [ -n "$sk" ] && [ -n "$st" ] || return 1
    export AWS_ACCESS_KEY_ID="$ak" AWS_SECRET_ACCESS_KEY="$sk" AWS_SESSION_TOKEN="$st"
}

# list_profiles: sets PROFILES (array) from the aws CLI.
list_profiles() {
    local raw
    raw="$(aws configure list-profiles 2>&1)" || {
        echo "aws configure list-profiles failed: ${raw:0:200}" >&2
        return 1
    }
    mapfile -t PROFILES <<<"$raw"
}

# find_base_profile: sets BASE to the profile that holds access keys (EC2_BASE_PROFILE wins; one candidate is used;
# several are asked for). A role profile is never a candidate.
find_base_profile() {
    local p key
    BASE="${EC2_BASE_PROFILE:-}"
    if [ -z "$BASE" ]; then
        list_profiles || return 1
        CANDS=()
        for p in "${PROFILES[@]}"; do
            [ -n "$p" ] || continue
            key="$(aws configure get aws_access_key_id --profile "$p" 2>/dev/null)" || continue
            [ -n "$key" ] || continue
            aws configure get role_arn --profile "$p" >/dev/null 2>&1 && continue
            CANDS+=("$p")
        done
        case "${#CANDS[@]}" in
            0) echo "no profile with access keys found; run again with EC2_BASE_PROFILE=<name>" >&2; return 1 ;;
            1) BASE="${CANDS[0]}" ;;
            *)
                echo "several profiles hold access keys: ${CANDS[*]}" >&2
                read -r -p "profile to use: " BASE
                ;;
        esac
    fi
    [[ $BASE =~ ^[A-Za-z0-9._@-]+$ ]] || { echo "odd profile name [$BASE]" >&2; return 1; }
}

# mfa_serial_for <profile>: sets SERIAL (EC2_MFA_SERIAL wins, else the profile's own device).
mfa_serial_for() {
    SERIAL="${EC2_MFA_SERIAL:-}"
    if [ -z "$SERIAL" ]; then
        # The caller names itself: a policy for self-service MFA lists only user/<name>, so the call needs --user-name.
        local who uname
        who="$(aws sts get-caller-identity --profile "$1" --query Arn --output text 2>&1)" || {
            echo "cannot identify $1 (${who:0:200})" >&2
            return 1
        }
        uname="${who##*/}"
        [[ $who == *:user/* && $uname =~ ^[A-Za-z0-9+=,.@_-]+$ ]] || {
            echo "profile $1 is not an IAM user ($who); set EC2_MFA_SERIAL=<arn>" >&2
            return 1
        }
        SERIAL="$(aws iam list-mfa-devices --profile "$1" --user-name "$uname" --query 'MFADevices[0].SerialNumber' --output text 2>&1)" || {
            echo "cannot read the MFA device of $uname (${SERIAL:0:200}); set EC2_MFA_SERIAL=<arn>" >&2
            return 1
        }
    fi
    [[ $SERIAL =~ ^arn:aws:iam::[0-9]+:mfa/.+ ]] || { echo "no MFA device found for $1 (got [${SERIAL:0:100}]); set EC2_MFA_SERIAL=<arn>" >&2; return 1; }
}

# load_session: with no credentials in the environment, use the session session.sh stored, if it has not expired.
# It runs for every script that sources this file, so launch, results and kill all see the same session.
load_session() {
    local f="$EC2_STATE_DIR/session.env" exp
    [ -z "${EC2_NO_SESSION:-}" ] || return 0 # scripts that probe other profiles leave the stored session alone
    [ -z "${AWS_ACCESS_KEY_ID:-}" ] || return 0
    [ -f "$f" ] || return 0
    exp="$(sed -n 's/^# expires_epoch=//p' "$f")"
    if [[ $exp =~ ^[0-9]+$ ]] && [ "$(date +%s)" -lt "$exp" ]; then
        # shellcheck source=/dev/null
        . "$f"
        EC2_SESSION_EXPIRES="$exp"
        say "using the session stored in state/session.env (expires $(date -d "@$exp" '+%F %T'))" >&2
    else
        say "the session stored in state/session.env has expired; ignoring it (run session.sh again)" >&2
    fi
}
load_session
