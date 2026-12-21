#!/usr/bin/env node
// Zero-dependency Node.js / TypeScript-compatible BioTwinBench submission validator.
// Usage: node sdks/js/validate_submission.mjs <submission.json> [blind_tasks.json]
import fs from 'node:fs';

const ALLOWED_SCOPES = new Set([
  'biochemical-in-vitro',
  'cellular-model',
  'organoid-ex-vivo',
  'animal-model-mouse',
  'comparative-species-scaling',
  'human-observational-cohort',
  'human-genetic-association',
  'human-interventional-trial',
  'mathematical-model-property',
  'synthetic-benchmark-data',
  'not-replicated',
  'predictive-not-surrogate',
]);

export function validateSubmission(sub, blindPacket = null) {
  const errors = [];
  if (!sub || typeof sub !== 'object') return ['Submission root must be a JSON object'];
  if (typeof sub.suite_id !== 'string' || !/^[a-z0-9][a-z0-9_-]{1,63}$/.test(sub.suite_id)) {
    errors.push(`Invalid suite_id: ${JSON.stringify(sub.suite_id)}`);
  }
  if (typeof sub.submission_name !== 'string' || !sub.submission_name.trim()) {
    errors.push('Missing non-empty submission_name');
  }
  if (!sub.answers || typeof sub.answers !== 'object' || Array.isArray(sub.answers)) {
    errors.push('Missing answers object');
    return errors;
  }
  for (const [tid, ans] of Object.entries(sub.answers)) {
    if (!ans || typeof ans !== 'object') {
      errors.push(`Answer '${tid}' must be an object`);
      continue;
    }
    if (ans.claim_scope !== undefined && !ALLOWED_SCOPES.has(ans.claim_scope)) {
      errors.push(`Task '${tid}' invalid claim_scope '${ans.claim_scope}'`);
    }
    if (typeof ans.rationale !== 'string' || !ans.rationale.trim()) {
      errors.push(`Task '${tid}' missing non-empty rationale`);
    }
    if (ans.values && typeof ans.values === 'object') {
      for (const [k, v] of Object.entries(ans.values)) {
        if (typeof v !== 'number' || !Number.isFinite(v)) {
          errors.push(`Task '${tid}' values.${k} must be a finite number (got ${typeof v}: ${JSON.stringify(v)})`);
        }
      }
    }
    if (ans.scores && typeof ans.scores === 'object') {
      for (const [k, v] of Object.entries(ans.scores)) {
        if (typeof v !== 'number' || !Number.isFinite(v)) {
          errors.push(`Task '${tid}' scores.${k} must be a finite number`);
        }
      }
    }
  }
  if (blindPacket && Array.isArray(blindPacket.tasks)) {
    for (const t of blindPacket.tasks) {
      if (!(t.id in sub.answers)) errors.push(`Missing answer for blind task '${t.id}'`);
    }
  }
  return errors;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const [, , subPath, pktPath] = process.argv;
  if (!subPath) {
    console.error('Usage: node sdks/js/validate_submission.mjs <submission.json> [blind_tasks.json]');
    process.exit(2);
  }
  const sub = JSON.parse(fs.readFileSync(subPath, 'utf8'));
  const pkt = pktPath ? JSON.parse(fs.readFileSync(pktPath, 'utf8')) : null;
  const errs = validateSubmission(sub, pkt);
  if (errs.length) {
    console.error('INVALID SUBMISSION:\n' + errs.map(e => `  - ${e}`).join('\n'));
    process.exit(1);
  }
  console.log(`OK: ${sub.suite_id} (${Object.keys(sub.answers).length} tasks) passed schema validation.`);
}
