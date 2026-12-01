"""Publish accuracy, pass@8 and pass@16 matrices with settings and commands."""
import csv
import html
import json
from pathlib import Path
import shlex
import re
import time
import yaml
from checkpoint_selection_policy import ASSETS, WORK, specs
from methods_experiment_document import nested_metrics

ROOT = Path('/root/KL-in-LLM-RL')
BENCHMARKS = [('math500','MATH500'),('aime24','AIME24'),('aime25','AIME25'),
              ('amc23','AMC23'),('olympiadbench','OlympiadBench'),('minerva_math','Minerva Math')]
LABELS = dict(base='Qwen3-1.7B-Base',frpo='FRPO 原始（历史实验）',frpo_tolerance='FRPO 容忍区间 ε=0.2（历史实验）',
              ktg='KTG',grpo_no_kl='GRPO 无 KL',grpo_kl_loss='GRPO KL-loss',grpo_kl_reward='GRPO KL-reward',
              frpo_local_loss='FRPO-local-loss（k1）',
              frpo_local_loss_tolerance='FRPO-local-loss＋容忍区间 ε=0.2（k1兼容）')


def get(mapping,path,default=None):
    value = mapping
    for part in path.split('.'):
        if not isinstance(value,dict) or part not in value:
            return default
        value = value[part]
    return value


def render():
    plan = json.loads((WORK/'plan.json').read_text())
    state = json.loads((WORK/'state.json').read_text())
    policy_file = WORK/'checkpoint-selection.json'
    policy = json.loads(policy_file.read_text()) if policy_file.exists() else {'runs':specs()}
    old_plan = json.loads((ASSETS/'frpo-optimized-plan-v2.json').read_text())
    base_plan_file=WORK/'base-evaluation-plan.json'
    base_plan=json.loads(base_plan_file.read_text()) if base_plan_file.exists() else dict(
        model=str(ASSETS/'models/Qwen3-1.7B-Base'),evaluation_tag='qwen3-1.7b-base-eval16-20261126-v1')
    import_manifest=ASSETS/'pipelines/frpo-local-s250-20261126-v1/historical-swanlab-import.json'
    comparison_imports=json.loads(import_manifest.read_text()).get('runs',{}) if import_manifest.exists() else {}
    specifications=list(policy['runs'])+[dict(method='base',name='Qwen3-1.7B-Base',
        run=base_plan['model'],evaluation_step=0,maximum_step=0,active=False)]
    records = []
    for spec in specifications:
        method,name = spec['method'],spec['name']
        historical = method in ('frpo','frpo_tolerance')
        is_base=method=='base'
        stopped=spec.get('stopped')
        owner_state=json.loads((Path(spec['source_suite'])/'state.json').read_text()) if spec.get('source_suite') else state
        tag = base_plan['evaluation_tag'] if is_base else (name+'-pass16-20261125-v1' if historical else name+'-eval16')
        config_file = ASSETS/'runs'/name/'config.yaml'
        if is_base: config_file=Path(base_plan['model'])/'config.json'
        config = yaml.safe_load(config_file.read_text()) if config_file.exists() else {}
        actor = get(config,'actor_rollout_ref.actor',{})
        evaluation = None
        result_file = ASSETS/'eval'/tag/'nested_pass8_pass16.json'
        if result_file.exists():
            evaluation = json.loads(result_file.read_text())
            if 'pass_at_1' not in evaluation:
                evaluation=nested_metrics(ASSETS/'eval'/tag)
        elif (ASSETS/'eval'/tag/'summary.json').exists():
            evaluation = nested_metrics(ASSETS/'eval'/tag)
        canonical = (base_plan['model'] if is_base else
            (None if stopped else str(Path(spec['run'])/f'global_step_{spec["evaluation_step"]}'/'actor')))
        if is_base:
            training_command="echo 'Base model: no training required'"
        elif historical:
            regularizer = 'original' if method=='frpo' else 'tolerance'
            env = dict(old_plan['environment'],REFERENCE_REGULARIZER=regularizer,
                       EXPERIMENT_NAME=name+'-repeat01')
            training_command = 'env '+ ' '.join(shlex.quote(str(k)+'='+str(v)) for k,v in env.items())
            training_command += ' bash /root/KL-in-LLM-RL/launch_frpo.sh --foreground '
            training_command += ' '.join(shlex.quote(v) for v in old_plan['training_overrides'])
        elif method.startswith('frpo_local_loss'):
            training_command=(f'PROJECT_NAME=frpo-ktg-methods-250 EXPERIMENT_NAME={shlex.quote(name+"-repeat01")} '
                f'bash /root/KL-in-LLM-RL/launch_frpo_local_250.sh {method} --foreground')
        else:
            training_command = (f'EXPERIMENT_NAME={shlex.quote(name+"-repeat01")} '
                f'LOCAL_KL_COEF={plan["local_kl_coef"]} REWARD_KL_COEF={plan["reward_kl_coef"]} '
                f'KTG_BETA={plan["ktg_beta"]} bash /root/KL-in-LLM-RL/launch_methods_250.sh {method} --foreground')
        settings = {
            '模型':get(config,'actor_rollout_ref.model.path',plan['model']),
            '训练环境':'conda kl-rl；8 × A100 40GB',
            '训练数据':get(config,'data.train_files',str(ASSETS/'data/dapo_filter.parquet')),
            '计划训练步数':get(config,'trainer.total_training_steps',250),
            '已保存最大步数':spec.get('maximum_step'),
            '评测目标步数':spec['evaluation_step'],
            '学习率':get(config,'actor_rollout_ref.actor.optim.lr',1e-6),
            'seed':get(config,'data.seed',42),
            '精度 / entropy coefficient':[get(config,'actor_rollout_ref.model.model_dtype','bfloat16'),actor.get('entropy_coeff',0)],
            'batch / mini / group':[get(config,'data.train_batch_size',64),actor.get('ppo_mini_batch_size',16),get(config,'actor_rollout_ref.rollout.n',5)],
            'prompt / response 上限':[get(config,'data.max_prompt_length',2048),get(config,'data.max_response_length',4096)],
            'PPO epochs / loss aggregation':[actor.get('ppo_epochs',1),actor.get('loss_agg_mode','token-mean')],
            'PPO clipping':[actor.get('clip_ratio',.2),actor.get('clip_ratio_low',.2),actor.get('clip_ratio_high',.2)],
            'actor token budget':actor.get('ppo_max_token_len_per_gpu',12288),
            'actor param / optimizer offload':[get(actor,'fsdp_config.param_offload',False),get(actor,'fsdp_config.optimizer_offload',False)],
            'rollout TP / GPU memory / CUDA Graphs':[get(config,'actor_rollout_ref.rollout.tensor_model_parallel_size',1),get(config,'actor_rollout_ref.rollout.gpu_memory_utilization',.55),not get(config,'actor_rollout_ref.rollout.enforce_eager',False)],
            'advantage estimator':get(config,'algorithm.adv_estimator','grpo'),
            '原有KL-loss 开关 / 类型 / 系数':[actor.get('use_kl_loss',method in ('ktg','grpo_kl_loss')),actor.get('kl_loss_type','k3'),actor.get('kl_loss_coef',.01)],
            'KL-reward 开关 / 类型 / 系数':[get(config,'algorithm.use_kl_in_reward',method=='grpo_kl_reward'),get(config,'algorithm.kl_penalty','kl'),get(config,'algorithm.kl_ctrl.kl_coef',.01)],
            'KTG 开关 / 未来系数':[get(config,'ktg.enabled',method=='ktg'),get(config,'ktg.beta',4.5)],
            'FRPO 开关 / eta / 估计器 / 正则方式 / ε':[get(config,'algorithm.adv_estimator')=='prm' and get(config,'prm.eta',0)!=0,get(config,'prm.eta',0),get(config,'prm.kl_estimator','reverse_k1'),get(config,'prm.reference_regularizer','original'),get(config,'prm.reference_epsilon',.2)],
            'FRPO局部位置 / 独立局部系数':[get(config,'prm.local_placement','loss' if method.startswith('frpo_local_loss') else 'advantage'),
                .01 if method.startswith('frpo_local_loss') else 0],
            'SwanLab project':get(config,'trainer.project_name','frpo-ktg-methods-250' if not historical else 'frpo-optimized-10h-v2'),
            'checkpoint 选择':'历史最佳验证模型' if historical else '固定第250步模型',
            '验证设置':'Math500 固定前256题，每题n4，temperature=1，每25步验证',
            '评测设置':'六集共1546题；每题n16；temperature=1，top_p=1，seed42，response4096，context6144，DP8/TP1，memory0.70，maxseq32，eager=true',
        }
        if stopped:
            settings.update({'最后记录训练步数':stopped['last_logged_training_step'],
                'checkpoint 选择':'按用户要求停止；仅保留最大checkpoint，不作最终评测',
                '评测目标步数':None,'停止原因':stopped['reason']})
        if is_base:
            settings={'模型':base_plan['model'],'模型状态':'预训练Base，未作本轮RL训练',
                '训练步数':0,'评测设置':settings['评测设置'],'推理环境':settings['训练环境']}
        record = dict(spec,label=LABELS[method],settings=settings,evaluation_tag=tag,evaluation=evaluation,
            effective_config=str(config_file),evaluation_checkpoint_dir=canonical,
            evaluation_checkpoint_exists=bool(canonical and Path(canonical).is_dir()),training_command=training_command,
            evaluation_command=("echo 'KL-reward stopped: no evaluation checkpoint selected'" if stopped else f'bash /root/KL-in-LLM-RL/launch_methods_250.sh eval {method} {method}-pass16-repeat01 {shlex.quote(name)}'),
            training_log_dir=str(ASSETS/'runs'/name),
            evaluation_log=str(ASSETS/'eval'/tag/'eval.log'),
            evaluation_records=str(ASSETS/'eval'/tag/'results.jsonl'))
        logs = [ASSETS/'runs'/name/'console.log']
        logs += sorted((ASSETS/'runs'/name).glob('recovery-*/*console*.log'))
        urls = []
        for log in logs:
            if log.exists():
                urls += re.findall(r'https://swanlab\.cn/[^\s\x1b]+/runs/[a-z0-9]+',log.read_text(errors='replace'))
        record['swanlab_urls'] = list(dict.fromkeys(urls))
        record['swanlab_experiment_name']=get(config,'trainer.experiment_name',name)
        record['comparison_swanlab_import']=comparison_imports.get(method)
        record['startup_attempts']=[attempt for attempt in owner_state.get('interrupted_attempts',[])
                                   if attempt['stage']==method+'-train']
        record['status']='已完成评测' if evaluation else ('已停止，未评测' if stopped else
            (owner_state['status']+': '+owner_state.get('stage','prepared')
             if owner_state.get('stage','').startswith(method+'-') else '待运行或评测中'))
        if is_base:
            record['training_log_dir']='无需训练'
        record['timing_seconds'] = {key:value for key,value in owner_state.get('stage_seconds',{}).items()
                                    if key.startswith(method+'-')}
        records.append(record)
    # Requested orientation: methods are rows, six benchmarks are columns.
    records.sort(key=lambda r:['base','grpo_no_kl','grpo_kl_loss','grpo_kl_reward','frpo','frpo_tolerance','ktg',
                              'frpo_local_loss','frpo_local_loss_tolerance'].index(r['method']))
    commands = ['#!/usr/bin/env bash','set -euo pipefail',
        '# Use a fresh experiment/output suffix for each repeat; defaults below use repeat01.',
        'export HF_HOME=/root/autodl-tmp/huggingface',
        'export HF_HUB_CACHE=$HF_HOME/hub','export HF_DATASETS_CACHE=$HF_HOME/datasets',
        'export TRANSFORMERS_CACHE=$HF_HOME/transformers','export DIFFUSERS_CACHE=$HF_HOME/diffusers',
        'cd /root/KL-in-LLM-RL','case "${1:-help}" in']
    for record in records:
        commands += [f'  train-{record["method"]}) {record["training_command"]} ;;',
                     f'  eval-{record["method"]}) {record["evaluation_command"]} ;;']
    commands += ['  summarize) bash launch_methods_250.sh summarize ;;',
                 '  local-all-new) RUN_TAG=repeat01 SUITE_ID=frpo-local-repeat01 bash launch_frpo_local_250.sh all --start ;;',
                 '  all-new) RUN_TAG=repeat01 SUITE_ID=ktg-grpo-repeat01 bash launch_methods_250.sh all ;;',
                 '  *) echo "Usage: $0 train-METHOD | eval-METHOD | summarize | all-new" ;;','esac','']
    temporary = WORK/'reproduce-commands.partial'
    temporary.write_text('\n'.join(commands),encoding='utf-8')
    temporary.replace(WORK/'REPRODUCE_COMMANDS.sh')
    escape = lambda value:html.escape(str(value))
    def matrix(metric,title):
        rows = []
        for record in records:
            values = {r['dataset']:r[metric] for r in (record['evaluation'] or {}).get('datasets',[])}
            row = [record['label']]+[f'{100*values[d]:.2f}%' if d in values else ('已停止，未评测' if record.get('stopped') else '待评测') for d,_ in BENCHMARKS]
            rows.append(row)
        filename = {'pass_at_1':'pass_at_1.csv','pass_at_8':'pass_at_8.csv','pass_at_16':'pass_at_16.csv'}[metric]
        with (WORK/filename).open('w',newline='',encoding='utf-8-sig') as stream:
            writer = csv.writer(stream)
            writer.writerow(['方法']+[label+' (%)' for _,label in BENCHMARKS])
            writer.writerows([[row[0]]+[v.removesuffix('%') for v in row[1:]] for row in rows])
        header = ['方法']+[label for _,label in BENCHMARKS]
        return '<h2>'+title+'</h2><table><thead><tr>'+''.join('<th>'+escape(v)+'</th>' for v in header)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'
    tables = matrix('pass_at_1','Accuracy / pass@1')+matrix('pass_at_8','pass@8')+matrix('pass_at_16','pass@16')
    details = ''
    for record in records:
        details += '<section><h2>'+escape(record['label'])+'</h2><p>实验名：<code>'+escape(record['name'])+'</code></p>'
        details += '<p>状态：'+escape(record['status'])+'</p>'
        details += '<p>SwanLab实际实验名：<code>'+escape(record['swanlab_experiment_name'])+'</code></p>'
        if record['startup_attempts']:
            details += '<p>启动/恢复尝试记录：<code>'+escape(record['startup_attempts'])+'</code></p>'
        details += '<dl>'+''.join('<dt>'+escape(k)+'</dt><dd>'+escape(v)+'</dd>' for k,v in record['settings'].items())+'</dl>'
        details += '<h3>评测 checkpoint / 模型目录</h3><pre>'+escape(record['evaluation_checkpoint_dir'] or '无：按要求停止，未选择评测模型')+'</pre>'
        details += '<p>'+('Base直接推理；训练模型可以重新合并评测。' if record['evaluation_checkpoint_exists'] else ('已终止训练，最大checkpoint仍按策略保留。' if record.get('stopped') else '目标 checkpoint 尚未生成；不能用较早权重冒充。'))+'</p>'
        details += '<h3>单独复现训练命令</h3><pre>'+escape(record['training_command'])+'</pre>'
        details += '<h3>对保留 checkpoint 重新评测</h3><pre>'+escape(record['evaluation_command'])+'</pre>'
        details += '<p>实际有效配置：<code>'+escape(record['effective_config'])+'</code><br>训练日志（metrics.jsonl、console.log）：<code>'+escape(record['training_log_dir'])+'</code><br>评测日志：<code>'+escape(record['evaluation_log'])+'</code><br>逐题回答和判分：<code>'+escape(record['evaluation_records'])+'</code></p>'
        details += '<p>SwanLab：'+('，'.join('<a href="'+escape(url)+'">'+escape(url)+'</a>' for url in record['swanlab_urls']) or ('Base推理未新建训练run' if record['method']=='base' else '见训练日志'))+'</p>'
        imported=record.get('comparison_swanlab_import')
        if imported and imported['status']=='complete':
            details += '<p>同一对比project中的历史指标副本：<a href="'+escape(imported['url'])+'">'+escape(imported['name'])+'</a>。由原始日志逐步导入，没有重新训练；原始日志哈希与来源记录于historical-swanlab-import.json。</p>'
        details += '<p>已完成阶段的耗时（秒；恢复组为所有有效/中断尝试的活动耗时之和）：<code>'+escape(record['timing_seconds'])+'</code></p></section>'
    diagnosis = ''
    diagnostic_file = WORK/'kl-reward-diagnostic.json'
    if diagnostic_file.exists():
        diagnostic = json.loads(diagnostic_file.read_text())
        reward = diagnostic['methods']['grpo_kl_reward']
        trajectory = '；'.join(f'step{row["step"]}: {100*row["mean_at_4"]:.2f}%' for row in reward['validation'])
        diagnosis = ('<h2>KL-reward 训练效果诊断</h2><p>固定Math500前256题的验证mean@4轨迹：'+trajectory+
            '。这是每题4次采样的平均正确率，不能当作最终pass@8或pass@16。当前表现为学习停滞，尚不能仅凭训练日志判定已复现论文中的完全collapse。</p>'+
            '<p>截至step'+str(reward['last_step'])+'，数值指标NaN/Inf计数为'+str(reward['nonfinite_count'])+
            '。最近20步的训练正确率、熵及梯度等均值：<code>'+escape(reward['tail_means'])+'</code>。</p>'+
            '<p>已核对开关：<code>'+escape(reward['effective_switches'])+'</code>。KL先扣进奖励再作组内标准化；其改变优势排序与尺度是可能原因，当前未记录逐组数据以验证该因果解释。诊断原始记录：kl-reward-diagnostic.json。最终按250步模型的六集结果报告，不将进程运行正常等同于模型有效学习。</p>')
    analysis=''
    analysis_file=ASSETS/'pipelines/frpo-local-s250-20261126-v1/final-analysis.json'
    if analysis_file.exists():
        result=json.loads(analysis_file.read_text())
        analysis='<h2>新增两组的等预算比较</h2><p>以下总体指标按1546道题加权；差值为容忍组减第一组，单位为百分点。</p>'
        for row in result['comparisons']:
            label={'pass_at_1':'Accuracy/pass@1','pass_at_8':'pass@8','pass_at_16':'pass@16'}[row['metric']]
            analysis+=f'<p>{label}：第一组 {100*row["first"]:.2f}%，容忍组 {100*row["tolerance"]:.2f}%；差值 {100*row["difference"]:+.2f} pp；配对题目bootstrap参考95%区间 [{100*row["ci95"][0]:+.2f}, {100*row["ci95"][1]:+.2f}] pp。</p>'
        analysis+='<p>bootstrap在各benchmark内按题目配对重采样20000次，保留每题整组16个回答。区间只反映固定训练模型下题目重采样的不确定性，不包含训练种子方差，未作多重比较校正。历史原始FRPO评测step275，不能用这次对比直接证明局部位置的因果优势；需要相同250步FRPO基线及多训练种子验证。</p>'
        analysis+='<p>已核验：两组均有唯一0–250步日志、实际执行独立局部loss、系数0.01、训练退出码0、评测题目/提示词指纹一致，且核心学习代码与启动时scripts-r4快照哈希一致。启动初始化中断发生在任何训练更新之前，已完整归档。记录见新增队列目录的final-analysis.json。</p>'
    text = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>FRPO KTG 与 GRPO 实验记录</title>
<style>body{{font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;max-width:1240px;margin:32px auto;padding:0 24px;color:#172033}}table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{padding:10px 8px;border:1px solid #ddd;text-align:right}}th:first-child,td:first-child{{text-align:left}}th{{background:#edf2fa}}section{{margin-top:35px;border-top:1px solid #ddd}}dt{{font-weight:650;margin-top:8px}}dd{{margin-left:0}}pre,code{{white-space:pre-wrap;overflow-wrap:anywhere}}pre{{background:#f4f6f8;padding:14px}}h2{{margin-top:28px}}</style>
<h1>FRPO KTG 与 GRPO 实验记录</h1><p>每行是一种方法，每列是一个 benchmark。表内单位为百分比；待完成实验标为“待评测”，不填造零值。KTG、GRPO无KL、GRPO KL-loss固定训练250步并评测第250步；KL-reward按用户要求在最后记录205步时终止，保留step200，不再作最终评测。历史 FRPO 两组训练/选模步数不同，不能视为完全等预算对照。</p>
<p>按最新要求新增Accuracy/pass@1表：每题16次采样中正确回答数除以16，再对题目平均，等于无偏pass@1估计；推理temperature=1，不是greedy。它与mean@16数值相同，与“至少一次正确”的pass@16不同。</p>
<p>新增两组局部位置实验均为250步：FRPO-local-loss使用严格未来k1优势与独立局部IS-k1 loss；其容忍版本使用gε(z)=exp(−d)+d−exp(−z)，d=z−clip(z,log(1−ε),log(1+ε))。ε=0精确恢复k1，保留原始k1控制变量及+1边界约定；与历史FRPO容忍组的k3成本不同。两组β=0.01，不作长度归一化、不使用KTG；局部loss与PPO使用相同全局token聚合。SwanLab project统一frpo-ktg-methods-250。历史FRPO为275步，不能据此单独证明局部位置更优；新增两组之间为等预算容忍消融。</p>
<p>pass@8使用同一批16个回答中的前8个，pass@16使用全部16个，均统计至少一次回答正确的题目比例。每个方法评测1546题，temperature=1。历史独立n8评测另存，不与本表嵌套指标混用。</p>{tables}
<h2>统一启动与缓存</h2><pre>cd /root/KL-in-LLM-RL
bash launch_methods_250.sh all
# 全新队列需新名称，避免覆盖：
RUN_TAG=repeat01 SUITE_ID=ktg-grpo-repeat01 bash launch_methods_250.sh all</pre>
<p>新增两组完整队列：<code>bash /root/KL-in-LLM-RL/launch_frpo_local_250.sh all --start</code>。各组独立初始化、训练→合并→六集n16评测，再开始下一组。</p>
<p>各方法训练和重新评测命令统一保存于本目录 <code>REPRODUCE_COMMANDS.sh</code>，例如 <code>bash REPRODUCE_COMMANDS.sh train-ktg</code>。默认repeat01后缀每次复现都需换成未使用名称。</p>
<p>单独训练和评测命令见各方法。启动脚本在运行程序前设置以下缓存，所有文件均位于数据盘：</p><pre>export HF_HOME=/root/autodl-tmp/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export DIFFUSERS_CACHE=$HF_HOME/diffusers</pre>
<h2>checkpoint 保留规则</h2><p>每组仅保留实际评测步骤和已保存最大步骤对应的模型；两者相同只保留一个 checkpoint 状态。训练中只为最新已提交 checkpoint 保留不重复占用权重空间的硬链接备份，以防原生轮转先删旧目录；训练结束清除此备用目录。写入中的目录不清理。最优验证模型只有被用于评测或恰为最大步骤时才保留；历史验证分数仍保留在日志中。</p>
<p>80 GiB为运行底线，保存checkpoint前检查110 GiB写入余量。源checkpoint保留；已完成评测的HF合并副本可以重建，清理记录见 merged-copy-cleanup-20261126.json。新的checkpoint目录映射见 checkpoint-selection.json。</p>
<h2>算法区别</h2><p>KTG保留可微局部k3 KL loss，使用旧策略与参考策略的k3成本，严格只累计当前token之后的位置，除以整条回答有效长度，修正优势后停止该分支梯度。KTG与KL-loss本轮局部系数均为{plan['local_kl_coef']}，KTG未来系数{plan['ktg_beta']}；稿件原局部系数0.001和模型规模不同，此次为共同设置下的算法比较。</p>
{analysis}{details}{diagnosis}<h2>恢复与解释范围</h2><pre>{escape(json.dumps(state.get('recoveries',[]),ensure_ascii=False,indent=2))}</pre>
<p>KL-loss从第125步恢复，126、127步原未保存更新被丢弃并重跑，最终模型路径仍对应250次更新。恢复了优化器、调度器、worker RNG及dataloader，但vLLM跨重启采样不保证位级一致。单训练种子和该恢复因素限制结论；Math500部分用于验证，另外五集未用于选模。已完成的新三组统一使用step250，不采用验证最佳权重。KL-reward已按要求停止，不能算作250步完成实验。</p>
<p>FRPO来源：<a href="https://arxiv.org/html/2601.10201">Future KL Regularized GRPO</a>。KTG来源为用户提供的稿件，哈希存于plan.json。当前启动脚本采用最新节省checkpoint的策略，历史实际配置以各组config.yaml及恢复备份为准。</p></html>'''
    temporary = WORK/'experiment-report.partial'
    temporary.write_text(text,encoding='utf-8')
    temporary.replace(WORK/'EXPERIMENT_REPORT.html')
    legacy=WORK/'experiments-legacy.partial'
    legacy.write_text(text,encoding='utf-8');legacy.replace(WORK/'EXPERIMENTS.html')
    output = dict(updated_at=time.time(),benchmark_columns=BENCHMARKS,methods=records,state=state)
    temporary = WORK/'experiment-report-json.partial'
    temporary.write_text(json.dumps(output,indent=2),encoding='utf-8')
    temporary.replace(WORK/'experiment_report.json')
    return output


if __name__=='__main__':
    render()
