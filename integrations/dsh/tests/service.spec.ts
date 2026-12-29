/**
 * The plugin against the real `memkernel serve`, so that a changed request or reply cannot go unnoticed.
 * MEMKERNEL_PYTHON names a Python that can import this repository's compiled memkernel; without it nothing runs here.
 */

import { spawn } from 'node:child_process'
import type { ChildProcess } from 'node:child_process'
import { once } from 'node:events'
import { existsSync, mkdirSync, mkdtempSync, realpathSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { createInterface } from 'node:readline'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { MemKernelClient, PROOF_MARKER } from '../src/client.ts'
import { harness, reply, say, shown, toolCall } from './fixtures.ts'

const python = process.env['MEMKERNEL_PYTHON'] ?? ''

describe.skipIf(python === '')('with the real service', () => {
  const base = realpathSync.native(mkdtempSync(join(tmpdir(), 'dsh-memkernel-')))
  const project = join(base, 'project')
  const service = { port: 0, dataDir: join(base, 'data') }
  let child: ChildProcess

  beforeAll(async () => {
    mkdirSync(project)
    child = spawn(python, [resolve(import.meta.dirname, 'service.py'), service.dataDir, project], {
      env: { ...process.env, PYTHONPATH: resolve(import.meta.dirname, '../../..') },
      stdio: ['pipe', 'pipe', 'inherit'],
    })
    const [line] = await Promise.race([
      once(createInterface({ input: child.stdout! }), 'line'),
      once(child, 'exit').then(() => { throw new Error('the service did not start') }),
    ]) as [string]
    service.port = Number(line)
  }, 60_000)

  afterAll(async () => {
    if (child.exitCode !== null) return
    child.stdin!.end()
    await once(child, 'exit')
  }, 60_000)

  it('recalls facts, marks superseded ones, and stores what the user said', async () => {
    expect(existsSync(join(service.dataDir, PROOF_MARKER))).toBe(true) // so every call below checks the proof first
    const script = [toolCall('read', {}), reply('Noted.')]
    const { agent, model, warnings, unload } = await harness(service, script, { config: { timeoutMs: 20_000 } })
    await say(await agent('a', { cwd: project }), 'My relay port is 7030.')
    await unload()
    expect(warnings).toEqual([])
    const first = shown(model.requests[0])
    expect(first).toContain('- [U] The relay port is 7020.')
    expect(first).toContain('- [U] (superseded) The relay port is 7010.')

    const client = new MemKernelClient({ ...service, timeoutMs: 20_000 })
    const flushed = await client['post']('/v1/flush', { project })
    expect(flushed).toMatchObject({ ok: true, committed: 2, last_error: null })
    expect(await client.profile(project)).toContain('My relay port is 7030.')
    const { items, profile, failing } = await client.recall(project, 'relay port 7030, read file content', 20)
    expect(failing).toBe(false)
    expect(profile).toContain('My relay port is 7030.')
    expect(items).toContainEqual({ text: 'My relay port is 7030.', src: 'U', superseded: false })
    expect(items).toContainEqual({ text: 'The relay port is 7010.', src: 'U', superseded: true })
    expect(items.filter(item => item.src === 'T').map(item => item.text)).toEqual([expect.stringContaining('file content')])
  }, 60_000)
})
