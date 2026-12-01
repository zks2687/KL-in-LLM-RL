"""Generate the unified HTML/JSON experiment log from saved settings and results."""
import csv
import hashlib
import html
import json
from pathlib import Path
import re
import time

EXPECTED = dict(math500=500,aime24=30,aime25=30,amc23=40,olympiadbench=674,minerva_math=272)


def nested_metrics(folder):
    folder = Path(folder)
    counts = {d:dict(questions=0,pass8=0,pass16=0,correct16=0,correct_first=0) for d in EXPECTED}
    fingerprint = []
    seen = set()
    with (folder/'results.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            key = (row['dataset'],row['row_index'])
            assert key not in seen and row['num_rollouts'] == len(row['rollouts']) == 16
            seen.add(key)
            values = [int(r['correct']) for r in row['rollouts']]
            assert sum(values) == row['correct_count']
            count = counts[key[0]]
            count['questions'] += 1
            count['pass8'] += int(any(values[:8]))
            count['pass16'] += int(any(values))
            count['correct16'] += sum(values)
            count['correct_first'] += values[0]
            fingerprint.append((key,row['ground_truth'],row['formatted_prompt']))
    assert {d:c['questions'] for d,c in counts.items()} == EXPECTED
    datasets = [dict(dataset=d,questions=c['questions'],pass_at_8=c['pass8']/c['questions'],
        pass_at_16=c['pass16']/c['questions'],mean_at_16=c['correct16']/(16*c['questions']),
        pass_at_1=c['correct16']/(16*c['questions']),first_sample_accuracy=c['correct_first']/c['questions'],
        **{k:c[k] for k in ('pass8','pass16','correct16')}) for d,c in counts.items()]
    total = sum(c['questions'] for c in counts.values())
    result = dict(samples_per_question=16,num_questions=total,datasets=datasets,
        pass_at_8=sum(c['pass8'] for c in counts.values())/total,
        pass_at_16=sum(c['pass16'] for c in counts.values())/total,
        mean_at_16=sum(c['correct16'] for c in counts.values())/(total*16),
        pass_at_1=sum(c['correct16'] for c in counts.values())/(total*16),
        first_sample_accuracy=sum(c['correct_first'] for c in counts.values())/total,
        pass_at_1_definition='Accuracy / unbiased pass@1 estimate: correct samples divided by 16 times question count, under temperature=1 sampling. Not greedy decoding.',
        question_fingerprint=hashlib.sha256(json.dumps(sorted(fingerprint),sort_keys=True).encode()).hexdigest(),
        pass_at_8_definition='Empirical success among the first 8 of the same 16 samples; pass@16 uses all 16.')
    (folder/'nested_pass8_pass16.json').write_text(json.dumps(result,indent=2))
    return result


def render_document(assets,work,plan,state):
    assets,work = Path(assets),Path(work)
    records = []
    historical = json.loads((assets/'pipelines/frpo-optimized-20261125-v2/state.json').read_text())
    for regularizer in ('original','tolerance'):
        old_plan = json.loads((assets/'frpo-optimized-plan-v2.json').read_text())
        group = next(g for g in old_plan['groups'] if g['regularizer']==regularizer)
        tag = group['name']+'-pass16-20261125-v1'
        record = dict(method='historical_frpo_'+regularizer,name=group['name'],
            status='historical adaptive-step run',evaluation_tag=tag,
            model_selection=historical['model_selection'][regularizer],
            local_kl_coef=0,future_coef=.01,steps=historical['model_selection'][regularizer]['actual_step'])
        if (assets/'eval'/tag/'summary.json').exists():
            cache = assets/'eval'/tag/'nested_pass8_pass16.json'
            record['evaluation'] = json.loads(cache.read_text()) if cache.exists() else nested_metrics(assets/'eval'/tag)
        records.append(record)
    for group in plan['groups']:
        method,name = group['method'],group['name']
        record = dict(group,status='pending',steps=250,eval_checkpoint_step=250,
            local_kl_coef=plan['local_kl_coef'] if method in ('ktg','grpo_kl_loss') else 0,
            reward_kl_coef=plan['reward_kl_coef'] if method=='grpo_kl_reward' else 0,
            future_coef=plan['ktg_beta'] if method=='ktg' else 0)
        if method+'-train' in state['completed']:
            record['status'] = 'training complete'
        if method+'-eval' in state['completed']:
            record['status'] = 'complete'
        if state.get('stage','').startswith(method+'-'):
            record['status'] = state['status']+': '+state['stage']
        stop = assets/'ckpts'/plan['project']/name/'training_stop.json'
        if stop.exists():
            record['model_selection'] = json.loads(stop.read_text())
        summary = assets/'eval'/group['evaluation_tag']/'nested_pass8_pass16.json'
        if summary.exists():
            record['evaluation'] = json.loads(summary.read_text())
        config = assets/'runs'/name/'config.yaml'
        record['effective_config'] = str(config)
        console = assets/'runs'/name/'console.log'
        if console.exists():
            urls = re.findall(r'https://swanlab\.cn/[^\s\x1b]+/runs/[a-z0-9]+',console.read_text(errors='replace'))
            if urls:
                record['swanlab_urls'] = list(dict.fromkeys(urls))
                record['swanlab_url'] = record['swanlab_urls'][-1]
        records.append(record)
    document = dict(updated_at=time.time(),settings=plan,state=state,experiments=records)
    temporary = work/'experiments.partial'
    temporary.write_text(json.dumps(document,indent=2))
    temporary.replace(work/'experiments.json')
    fields = ['method','dataset','questions','pass_at_8','pass_at_16','mean_at_16']
    with (work/'evaluation_results.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for record in records:
            for row in record.get('evaluation',{}).get('datasets',[]):
                writer.writerow(dict(method=record['method'],**{k:row[k] for k in fields if k!='method'}))
    def escape(value):
        return html.escape(str(value))
    def pct(value):
        return f'{100*value:.2f}%'
    table = ''
    for record in records:
        evaluation = record.get('evaluation',{})
        values = [record['method'],record['status'],record['steps'],
            record.get('eval_checkpoint_step',record.get('model_selection',{}).get('best_step','-')),
            pct(evaluation['pass_at_8']) if evaluation else '-',
            pct(evaluation['pass_at_16']) if evaluation else '-',
            pct(evaluation['mean_at_16']) if evaluation else '-']
        table += '<tr>'+''.join('<td>'+escape(v)+'</td>' for v in values)+'</tr>'
    details = ''
    for record in records:
        details += '<h3>'+escape(record['method'])+'</h3><p>Run: <code>'+escape(record['name'])+'</code><br>Status: '+escape(record['status'])+'</p>'
        if 'swanlab_url' in record:
            details += '<p>'+ ' · '.join('<a href="'+escape(url)+'">SwanLab episode '+str(i+1)+'</a>'
                for i,url in enumerate(record['swanlab_urls']))+'</p>'
        details += '<p>Local KL coefficient: '+str(record.get('local_kl_coef',0))+'; future coefficient: '+str(record.get('future_coef',0))+'; reward KL coefficient: '+str(record.get('reward_kl_coef',0))+'.</p>'
        if 'evaluation' in record:
            details += '<table><tr><th>Dataset</th><th>Questions</th><th>pass@8</th><th>pass@16</th><th>mean@16</th></tr>'
            for row in record['evaluation']['datasets']:
                values=[row['dataset'],row['questions'],pct(row['pass_at_8']),pct(row['pass_at_16']),pct(row['mean_at_16'])]
                details += '<tr>'+''.join('<td>'+escape(v)+'</td>' for v in values)+'</tr>'
            details += '</table>'
    body = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>KTG 与 GRPO 对照实验记录</title>
<style>body{{font:16px/1.65 system-ui;max-width:1150px;margin:35px auto;padding:0 24px;color:#172033}}table{{width:100%;border-collapse:collapse;font-size:14px}}td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:left}}code,pre{{overflow-wrap:anywhere;white-space:pre-wrap}}h2{{margin-top:32px}}</style>
<h1>KTG 与 GRPO 对照实验记录</h1><p>记录算法定义、有效配置、运行状态和六集评测结果。新增四组均固定训练250步，从同一 Qwen3-1.7B-Base 独立初始化，并评测第250步；历史 FRPO 两组因自适应早停而步数不同，单独标记，不视为等步数对照。</p>
<h2>算法与实现</h2><p>KTG 依据用户稿件《KL-to-Go》式18-24及算法1：d = exp(log πref − log πold) − (log πref − log πold) − 1；K(t) = sum(j&gt;t, d(j)) / L；A_KTG = stop_gradient(A_GRPO − β_KTG K)。保留原有可微局部 k3 KL loss，避免在优势中重复加入当前 token 成本。padding 在求指数前屏蔽，FP32 累加，非有限数值报错。</p>
<p>METHOD 参数：ktg、grpo_no_kl、grpo_kl_loss、grpo_kl_reward；也提供 frpo、frpo_tolerance 开关，但本轮新增队列只包含前四组。GRPO 无 KL 关闭两处正则；KL-loss 保留局部 k3 loss；KL-reward 使用固定系数的旧策略 k1 奖励惩罚，再做组内归一化。</p>
<p>KTG 与 KL-loss 的局部系数均为{plan['local_kl_coef']}，KTG 未来系数{plan['ktg_beta']}；KL-reward 系数{plan['reward_kl_coef']}。KTG 稿件原局部系数为0.001、模型为 DeepSeek-R1-Distill-Qwen-1.5B；此次使用共同配置进行算法比较，非原稿全部参数复现。可通过 LOCAL_KL_COEF、REWARD_KL_COEF、KTG_BETA 独立修改。</p>
<h2>共同 Setting</h2><p>8 × A100 40GB；conda kl-rl；batch64、mini16、group5；prompt2048、response4096；lr1e-6、seed42、PPO epoch1；动态 token budget12288；actor offload关闭；rollout TP1、memory0.55、maxseq64、batchedtoken8192、CUDA Graphs开启；loss aggregation沿用 token-mean。每25步验证 Math500 固定前256题 n4；保留最佳模型，但关闭平台期早停，最终统一评测 step250。</p>
<p>训练数据：{escape(assets/'data/dapo_filter.parquet')}。评测：Math500 500题、AIME24/25各30题、AMC23 40题、OlympiadBench 674题、Minerva Math 272题，共1546题。</p>
<h2>评测定义</h2><p>vLLM 每题生成16个回答，temperature1、top_p1、seed42、回答上限4096、context6144、TP1/DP8、memory0.70、maxseq32、generate batch8。pass@8取同一批回答中的前8个是否至少一个答对；pass@16取全部16个；mean@16统计所有回答的平均正确率。旧单独 n8 评测另行保留，表中统一使用新 n16 样本的嵌套指标。总体值按题目数加权。</p>
<h2>实验汇总</h2><table><tr><th>方法</th><th>状态</th><th>训练步数</th><th>评测模型步数</th><th>总体 pass@8</th><th>总体 pass@16</th><th>总体 mean@16</th></tr>{table}</table>
<h2>逐组记录</h2>{details}
<h2>运行与存储策略</h2><p>每组检查前20步的 loss、grad、verifier 和 KTG/局部KL指标；稳定后每5分钟由服务器监督器检查，不依赖频繁对话轮询。按训练→模型合并→六集 n16 推理→生成嵌套 pass@8/pass@16→下一组顺序运行。学习退化如实记录，不为提高结果临时改动某组参数。</p>
<p>最近三个 checkpoint 的模型与 best_actor 保留。磁盘底线80 GiB，写入 checkpoint 前同步要求110 GiB（含30 GiB余量）；运行期间短暂低于110 GiB不会被当作故障。空间紧张时回收已结束实验或当前运行更早已提交归档的优化器分片及其硬链接，保留模型、最佳权重、数据和推理结果；当前最新完整 checkpoint 和写入中的目录不清理。必要时将已结束实验转为模型快照并清除失效恢复指针。清理与空间检查使用进程间锁，记录于 storage-cleanup.jsonl。</p>
<h3>中断与恢复记录</h3><pre>{escape(json.dumps(state.get('recoveries',[]),ensure_ascii=False,indent=2))}</pre>
<h2>复现命令与路径</h2><pre>cd /root/KL-in-LLM-RL
bash launch_methods_250.sh all
# 单组：bash launch_methods_250.sh ktg --foreground
# 其余：grpo_no_kl、grpo_kl_loss、grpo_kl_reward
# 原稿局部系数：LOCAL_KL_COEF=0.001 bash launch_methods_250.sh ktg --foreground</pre>
<p>同一队列再次启动会继续或返回已有结果，不覆盖历史。全新复现实验：<code>RUN_TAG=repeat01 SUITE_ID=ktg-grpo-repeat01 bash launch_methods_250.sh all</code>。单组重复运行也应使用新 RUN_TAG 或 EXPERIMENT_NAME。</p>
<p>启动脚本：<code>/root/KL-in-LLM-RL/launch_methods_250.sh</code><br>各组有效配置与训练日志：<code>{escape(assets/'runs')}/&lt;name&gt;/config.yaml、metrics.jsonl、console.log</code><br>逐题回答与判分：<code>{escape(assets/'eval')}/&lt;tag&gt;/results.jsonl</code><br>本记录、状态及汇总：<code>{escape(work)}</code></p>
<h2>解释范围</h2><p>单训练种子，结果不能证明跨种子稳定提升。Math500部分用于验证与最佳模型记录；本轮按固定step250评测，避免最佳模型选取导致步数不同。历史 FRPO 最佳模型仍有选模偏差。基础模型、数据规模和训练预算与两篇论文部分设置不同。单一采样温度与4096回答上限也限制结果外推。</p>
<p>FRPO论文：<a href="https://arxiv.org/html/2601.10201">Future KL Regularized GRPO</a>。KTG来源为用户提供 paper_en.pdf，文件哈希记录在计划中。</p></html>'''
    temp = work/'experiments-html.partial'
    temp.write_text(body)
    temp.replace(work/'EXPERIMENTS.html')
    return document
