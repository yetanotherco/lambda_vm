import sys, re, csv, statistics as st, collections
sys.path.insert(0,'../py')
from chain import A, B, full, q
OUT=sys.argv[1]
pat=re.compile(r'^(base-opening-group-\d+|leaf-piece-.*|leaf-frame-.*|join-piece-.*|late-cut-wait|late-cut-go|wait-worker-connect-W0|worker-connected-W0)$')
def cols(get):
    order={}
    for a in full:
        for k,v in get(a).items():
            if k.endswith('#last') or pat.match(k): continue
            order.setdefault(k,[]).append(v)
    n=len(full)
    names=[k for k in order if len(order[k])>=0.3*n]
    names.sort(key=lambda k:(st.median(order[k]), k))
    return names
cn=cols(lambda a:a['s']); wn=cols(lambda a:a['w']['s'])
def ex(a, role, stage, key):
    x=(a if role=='C' else a['w'])['x'].get(stage,'')
    m=re.search(key+r'=([0-9.]+)', x); return m.group(1) if m else ''
def rng(a):
    for l in a['lines']:
        m=re.search(r'BLOCK CLUSTER RANGE 1: cycles (\d+)\.\.(\d+) · execute ([0-9.]+)s · walk ([0-9.]+) thread-s · build ([0-9.]+)s', l)
        if m: return m.groups()
    return ('','','','','')
def split(a):
    for l in a['lines']:
        m=re.search(r'windows collected at ([0-9.]+)s · run built at ([0-9.]+)s · finish ([0-9.]+)s · executor send-blocked ([0-9.]+)s · walker recv-wait ([0-9.]+)s', l)
        if m: return m.groups()
    return ('','','','','')
def owner(a, i):
    k=0
    for l in a['lines']:
        m=re.search(r'BLOCK OWNER COMMITS: groups (\d+) · wait for tables ([0-9.]+) · upload paid ([0-9.]+) · commit ([0-9.]+) · retire ([0-9.]+) \(summed\) · first done@([0-9.]+) · last done@([0-9.]+)', l)
        if m:
            if k==i: return m.groups()
            k+=1
    return ('',)*7
f=lambda v: '' if v is None else ('%.6f'%v)
with open(OUT+'/stages_coordinator.csv','w',newline='') as fh:
    w=csv.writer(fh)
    head=['block','attempt_id','attempt_start_unix_ms','cycles','windows','cut_window','count_pass_s','keccak256_calls','ecrec_calls','levels_clock_s','published_s']
    head+=['t_'+k for k in cn]
    head+=['own_range_first_cycle','own_range_end_cycle','own_execute_s','own_walk_thread_s','own_build_s','windows_collected_s','run_built_s','finish_s','executor_send_blocked_s','walker_recv_wait_s']
    head+=['streamed_commit_groups','streamed_wait_tables_s','streamed_upload_s','streamed_commit_s','streamed_retire_s','streamed_first_done_s','streamed_last_done_s']
    head+=['final_commit_groups','final_wait_tables_s','final_upload_s','final_commit_s','final_retire_s','final_first_done_s','final_last_done_s']
    head+=['leaf_prove_phase_a_s','leaf_prove_phase_b_s','join_prove_phase_a_s','join_prove_phase_b_s','wrap_prove_phase_a_s','wrap_prove_phase_b_s','proof_body_bytes']
    D=[('d_setup','attempt-start','execute-start'),('d_wait_cut','execute-start','cut-placed'),('d_prefix_pass','cut-placed','execute-prefix-done'),('d_execute_own_range','execute-prefix-done','execute-range-done'),('d_walk_lag_finish_streamed_commits','execute-range-done','range-build-done'),('d_plan','range-build-done','plan-assembled'),('d_finish_group_commit','final-commits-start','wait-global-groups'),('d_global_groups_commit','global-groups-received','final-commits-done'),('d_range_built_to_bind','range-build-done','bind-sent-W0'),('d_worker_ready_to_bind','range-ready-received-W0','bind-sent-W0'),('d_openings','bind-sent-W0','base-openings-end'),('d_openings_end_to_leaf_prove','base-openings-end','leaf-prove-start'),('d_leaf_prove','leaf-prove-start','leaf-prove-end'),('d_worker_leaf_after_own_leaf','leaf-prove-end','leaf-received-W0'),('d_join_prove','join-prove-start','join-prove-end'),('d_join_to_wrap','join-prove-end','wrap-prove-start'),('d_wrap_prove','wrap-prove-start','wrap-prove-end'),('d_wrap_to_published','wrap-prove-end','PUBLISHED'),('d_bind_to_published','bind-sent-W0','PUBLISHED')]
    head+=[d[0] for d in D]
    w.writerow(head)
    for a in full:
        s=a['s']
        row=[a.get('block',''),a['id'],a['u']['attempt-start'],a['cycles'],a['windows'],a['cut'],a['pass'],a.get('keccak256',''),a.get('ecrec',''),a.get('levels',''),f(s['PUBLISHED'])]
        row+=[f(s.get(k)) for k in cn]
        row+=list(rng(a))+list(split(a))+list(owner(a,0))+list(owner(a,1))
        row+=[ex(a,'C','leaf-prove-end','phase_a'),ex(a,'C','leaf-prove-end','phase_b'),ex(a,'C','join-prove-end','phase_a'),ex(a,'C','join-prove-end','phase_b'),ex(a,'C','wrap-prove-end','phase_a'),ex(a,'C','wrap-prove-end','phase_b'),ex(a,'C','range-file-parts','body_bytes')]
        row+=[f(s[b]-s[x]) if x in s and b in s else '' for _,x,b in D]
        w.writerow(row)
with open(OUT+'/stages_worker.csv','w',newline='') as fh:
    w=csv.writer(fh)
    head=['block','attempt_id','cycles','cut_window','published_s_on_coordinator','worker_attempt_start_unix_ms','worker_clock_offset_s']
    head+=['t_'+k for k in wn]
    head+=['leaf_plan_prepared_s','leaf_prove_phase_a_s','leaf_prove_phase_b_s']
    D=[('d_wait_cut','execute-start','cut-placed'),('d_execute_own_range','cut-placed','execute-range-done'),('d_walk_lag_finish_streamed_commits','execute-range-done','range-build-done'),('d_final_commit','range-build-done','receipts-sent'),('d_idle_before_bind','receipts-sent','bind-received'),('d_assign_to_bind','assign-received','bind-received'),('d_openings','bind-received','base-openings-end'),('d_bind_to_leaf_compile','bind-received','leaf-compile-done'),('d_openings_end_to_leaf_prove','base-openings-end','leaf-prove-start'),('d_leaf_prove','leaf-prove-start','leaf-prove-end'),('d_leaf_end_to_sent','leaf-prove-end','leaf-sent')]
    head+=[d[0] for d in D]
    w.writerow(head)
    for a in full:
        b=a['w']; s=b['s']
        off=(b['u']['attempt-start']-a['u']['attempt-start'])/1000
        row=[a.get('block',''),a['id'],a['cycles'],a['cut'],f(a['s']['PUBLISHED']),b['u']['attempt-start'],'%.3f'%off]
        row+=[f(s.get(k)) for k in wn]
        row+=[ex(a,'W','leaf-plan-done','prepared'),ex(a,'W','leaf-prove-end','phase_a'),ex(a,'W','leaf-prove-end','phase_b')]
        row+=[f(s[y]-s[x]) if x in s and y in s else '' for _,x,y in D]
        w.writerow(row)
print(len(full),'rows;', len(cn),'coordinator stages;', len(wn),'worker stages')
open(OUT+'/.cols_c','w').write('\n'.join(cn)); open(OUT+'/.cols_w','w').write('\n'.join(wn))
import statistics
print('blocks', min(a['block'] for a in full), max(a['block'] for a in full), 'published median %.3f'%statistics.median(a['s']['PUBLISHED'] for a in full), 'levels median', statistics.median(a['levels'] for a in full))
