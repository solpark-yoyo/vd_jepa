#!/bin/bash
# =====================================================================================================
#  실행 환경 보정 (source 만 함, 몇 번 불러도 같음): docker·폐쇄망처럼 HOME·uid·TMPDIR 이 평소와 다른 곳에서도 돌게 한다.
#    HOME   비었거나 / 이거나 쓸 수 없으면 /tmp/vd_jepa_home_<uid>
#    USER   /etc/passwd 에 uid 가 없으면 USER·LOGNAME 을 채움 (getpass 용). docker 는 --user 0:0 (root) 으로 실행 권장
#    cache  ~/.cache 를 쓸 수 없으면 XDG_CACHE_HOME 을 쓸 수 있는 곳으로
#    TMPDIR 없으면 만들고, 만들 수 없으면 쓸 수 있는 곳으로 (상대 경로는 절대 경로로)
# =====================================================================================================
_rt_fb="/tmp/vd_jepa_home_$(id -u 2> /dev/null || echo 0)"
_rt_mk() { [[ "${DRY_RUN:-0}" == 1 ]] || mkdir -p "$1" 2> /dev/null; }                       # DRY_RUN 은 아무것도 만들지 않음
_rt_ok() { local d="$1"; while [[ ! -e "${d}" ]]; do d="$(dirname "${d}")"; done; [[ -d "${d}" && -w "${d}" ]]; }   # 있으면 그 폴더, 없으면 만들 수 있는 부모가 쓸 수 있나
if [[ -z "${HOME:-}" || "${HOME}" == / ]] || ! _rt_ok "${HOME}"; then export HOME="${_rt_fb}"; fi
_rt_mk "${HOME}"
if ! id -un > /dev/null 2>&1; then
  export USER="${USER:-vd}" LOGNAME="${LOGNAME:-${USER:-vd}}"
  [[ -n "${_RT_UID_WARNED:-}" ]] || { echo "[env] uid $(id -u) 가 /etc/passwd 에 없음: docker 는 --user 0:0 으로 실행 권장" >&2; export _RT_UID_WARNED=1; }
fi
_rt_ok "${XDG_CACHE_HOME:-${HOME}/.cache}" || export XDG_CACHE_HOME="${_rt_fb}/.cache"
_rt_mk "${XDG_CACHE_HOME:-${HOME}/.cache}"
export TMPDIR="${TMPDIR:-${HOME}/tmp}"; [[ "${TMPDIR}" == /* ]] || export TMPDIR="${PWD}/${TMPDIR}"
_rt_ok "${TMPDIR}" || export TMPDIR="${_rt_fb}/tmp"
_rt_mk "${TMPDIR}"
unset -f _rt_mk _rt_ok; unset _rt_fb
