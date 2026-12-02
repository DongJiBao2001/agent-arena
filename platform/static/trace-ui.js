// Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

function traceDuration(value){
  if(!Number.isFinite(value)) return '未计时';
  if(value<1) return `${Number((value*1000).toFixed(3))} ms`;
  return `${Number(value.toFixed(3))} s`;
}

function traceTimeRange(start, end, duration){
  return Number.isFinite(start) && Number.isFinite(end) && end >= start
    ? `${traceDuration(start)} → ${traceDuration(end)} · ${traceDuration(duration)}`
    : Number.isFinite(duration) ? `起止时间未记录 · ${traceDuration(duration)}` : '未计时';
}

function traceStepDuration(step){
  return step.kind==='tool' && step.native && !step.timing_source && step.elapsed_s===0 ? null : step.elapsed_s;
}

function traceToolSource(step){
  if(step.timing_basis==='local-tool') return '框架本地执行实测';
  if(step.timing_basis==='dsh-session') return '框架会话日志（调度至提交）';
  return ({mcp:'MCP 服务实测',central:'中央工具循环实测',sdk:'框架执行事件',observed:'仅有框架回传结果',
    protocol:'框架收尾协议',skipped:step.native?'MCP 服务校验':'中央工具循环'})[step.timing_source]
    || (step.native ? '旧版工具记录' : '');
}

function traceToolStatus(step){
  if(step.timing_source==='skipped'){
    const reason = ({not_exposed:'未注册',outside_scope:'超出资源范围'})[step.skip_reason] || '未分派';
    return `${reason} · 已跳过`;
  }
  if(step.timing_source==='protocol') return '已收尾';
  if(step.legacy_task_echo) return '疑似复用任务文本';
  return step.tool_ok===true ? '成功' : step.tool_ok===false ? '失败' : '状态未记录';
}

function traceExecutionLabel(execution){
  return ({framework:'框架自主执行',integrated:'实际集成',arena_loop:'Arena 工具循环',unverified:'执行方式待验证'})[execution?.track]
    || '历史执行方式';
}

function traceResourceLabel(mode){
  return ({native:'框架 MCP 挂载',egress:'出口注入',mixed:'混合挂载',none:'无资源挂载',unverified:'挂载待验证'})[mode]
    || '历史挂载方式';
}

function traceEvidenceLabel(evaluation){
  return ({verified:'已验证',failed:'未达标',unverified:'证据不足',not_applicable:'无需资源'})[evaluation?.resource_status]
    || (evaluation?.resources_verified==null ? '历史未判定' : evaluation.resources_verified?'已验证':'未达标');
}

function traceDocumentLines(step){
  return [...new Set((step.knowledge_sources || []).map(item =>
    [item.kb_name, item.doc, item.mode==='hybrid'?'混合检索':item.mode==='lexical'?'词法检索':item.mode,
     item.document_version].filter(Boolean).join(' · ')))];
}

function traceAttemptStatus(step){
  const parts = [];
  if(step.gateway_attempt>1) parts.push(`重试 ${step.gateway_attempt-1}`);
  if(step.status!=null) parts.push(`HTTP ${step.status}`);
  if(step.error && step.status==null) parts.push('请求异常');
  return parts.join(' · ');
}

function traceSummaryParts(summary){
  if(summary.trace_state==='disabled') return ['Trace 已关闭'];
  if(summary.trace_state==='missing') return ['没有采集到 Trace'];
  const parts = [];
  const add = (value, label) => { if(value!=null) parts.push(`${label} ${value} 次`); };
  add(summary.llm_calls, '模型轮次');
  add(summary.gateway_attempts, '网关尝试');
  if(summary.gateway_retries) add(summary.gateway_retries, '网关重试');
  if(summary.gateway_failures) add(summary.gateway_failures, '请求失败');
  if(summary.measurement==='gateway-v3'){
    add(summary.tool_requests, '工具请求');
    add(summary.tool_calls, '已记录执行');
    add(summary.verified_tool_calls, '有唯一执行凭据');
    if(summary.tool_failures) add(summary.tool_failures, '工具失败');
    if(summary.tool_observations) add(summary.tool_observations, '仅有框架回传');
    if(summary.tool_protocol_calls) add(summary.tool_protocol_calls, '框架协议');
    if(summary.tool_skipped) add(summary.tool_skipped, '工具跳过');
    if(summary.knowledge_lookups) add(summary.knowledge_lookups, '知识库预检索');
  }else if(summary.legacy_tool_records!=null || summary.tool_calls!=null){
    add(summary.legacy_tool_records ?? summary.tool_calls, '历史工具记录');
    if(summary.legacy_suspect_results) add(summary.legacy_suspect_results, '疑似复用任务文本');
  }
  if(summary.total_tokens==null && summary.usage_expected){
    parts.push(`Token 用量已报告 ${summary.usage_reported}/${summary.usage_expected} 次`);
  }
  if(summary.stream_measurement==='sdk_reconstructed') parts.push('SDK 流式响应由完整回包重建，首 Token 未采集');
  return parts;
}
