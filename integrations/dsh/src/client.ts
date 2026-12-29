/** HTTP client for a `memkernel serve` process on this computer. */

import { createHmac, randomBytes } from 'node:crypto'
import { access, readFile } from 'node:fs/promises'
import { request } from 'node:http'
import { homedir } from 'node:os'
import { join } from 'node:path'
import { HarnessError } from '@deepseek-ai/dsh-llm'

/** One recalled memory; `src` is U (said by the user), T (tool output) or A (said by an assistant). */
export interface MemoryItem {
  readonly text: string
  readonly src: string
  readonly superseded: boolean
}

export interface RecallResult {
  readonly items: readonly MemoryItem[]
  /** Lasting facts and rules stated by the user. */
  readonly profile: readonly string[]
  /** The service is up but cannot store new memories. */
  readonly failing: boolean
}

const MAX_RESPONSE_BYTES = 1024 * 1024

/**
 * File in the data directory of a service that can prove who it is. A program of another user cannot
 * create or remove it there, so it cannot pass itself off as an older service that lacks the proof.
 */
export const PROOF_MARKER = 'proves-identity'

/** What the service on `port` answers to `nonce`. Only a holder of the token can compute it. */
export function identityProof(token: string, port: number, nonce: string): string {
  return createHmac('sha256', token).update(`memkernel-identity:${port}:${nonce}`).digest('hex')
}

/**
 * Data directory of the service, which holds the token file.
 * Same rule as `default_data_dir()` in memkernel/serve.py.
 */
export function defaultDataDir(env: NodeJS.ProcessEnv = process.env, platform: string = process.platform): string {
  const override = env['MEMKERNEL_DATA_DIR']?.trim()
  if (override) return override.replace(/^~(?=$|[\\/])/, homedir())
  if (platform === 'win32') {
    return join(env['LOCALAPPDATA'] || join(homedir(), 'AppData', 'Local'), 'memkernel', 'serve')
  }
  if (platform === 'darwin') return join(homedir(), 'Library', 'Application Support', 'memkernel', 'serve')
  return join(env['XDG_DATA_HOME'] || join(homedir(), '.local', 'share'), 'memkernel', 'serve')
}

function unavailable(message: string, cause?: unknown): HarnessError {
  return new HarnessError(message, 'MEMKERNEL_UNAVAILABLE', { cause })
}

function strings(value: unknown): string[] {
  return Array.isArray(value) ? value.filter(item => typeof item === 'string') : []
}

export class MemKernelClient {
  constructor(private readonly options: { port: number; dataDir: string; timeoutMs: number }) {}

  async recall(project: string, query: string, maxItems: number, signal?: AbortSignal): Promise<RecallResult> {
    const body = await this.post('/v1/recall', { project, query, max_items: maxItems }, signal)
    const rows: unknown[] = Array.isArray(body['items']) ? body['items'] : []
    return {
      items: rows.flatMap((row) => {
        const { text, src, superseded } = (row ?? {}) as Record<string, unknown>
        return typeof text === 'string' && typeof src === 'string' ? [{ text, src, superseded: superseded === true }] : []
      }),
      profile: strings(body['profile']),
      failing: body['failing'] === true,
    }
  }

  async profile(project: string, signal?: AbortSignal): Promise<readonly string[]> {
    return strings((await this.post('/v1/profile', { project }, signal))['profile'])
  }

  async ingestTurn(project: string, user: string, assistant: string): Promise<void> {
    await this.post('/v1/ingest/turn', { project, user, assistant })
  }

  async ingestReport(project: string, task: string, text: string): Promise<void> {
    await this.post('/v1/ingest/report', { project, task, text })
  }

  private async post(path: string, body: object, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const { dataDir, timeoutMs } = this.options
    const deadline = AbortSignal.timeout(timeoutMs)
    let token: string
    let provesIdentity: boolean
    try {
      // Read on every call, so that a service started later is picked up.
      token = (await readFile(join(dataDir, 'token'), 'ascii')).trim()
      provesIdentity = await access(join(dataDir, PROOF_MARKER)).then(() => true, (error: NodeJS.ErrnoException) => {
        if (error.code === 'ENOENT') return false
        throw error
      })
    } catch (error) {
      throw unavailable(`no MemKernel token in ${dataDir} (start \`memkernel serve\`)`, error)
    }
    if (provesIdentity) await this.checkIdentity(token, deadline, signal)
    const { status, value } = await this.send('POST', path, deadline, signal, token, body)
    if (status !== 200) {
      const hint = status === 401 ? ' (token mismatch: check dataDir and port)' : ''
      throw unavailable(`MemKernel answered HTTP ${status}${hint}`)
    }
    if (value === undefined) throw unavailable('MemKernel sent an invalid answer')
    return value
  }

  /** Throws unless the program on the port knows the token. It is sent neither the token nor any text. */
  private async checkIdentity(token: string, deadline: AbortSignal, signal?: AbortSignal): Promise<void> {
    const { port } = this.options
    const nonce = randomBytes(32).toString('hex')
    const { status, value } = await this.send('GET', `/v1/identity?nonce=${nonce}`, deadline, signal)
    if (status !== 200 || value?.['proof'] !== identityProof(token, port, nonce)) {
      throw unavailable(`the program on 127.0.0.1:${port} is not the MemKernel service of dataDir, so nothing was sent to it`)
    }
  }

  /**
   * One request; `value` is missing if the answer is not a JSON object.
   * node:http rather than fetch: the global fetch may be routed through a proxy,
   * and it sends browser headers that the service refuses.
   */
  private send(
    method: string, path: string, deadline: AbortSignal, signal?: AbortSignal, token?: string, body?: object,
  ): Promise<{ status: number | undefined; value: Record<string, unknown> | undefined }> {
    const { port, timeoutMs } = this.options
    const data = body === undefined ? undefined : Buffer.from(JSON.stringify(body))
    return new Promise((resolve, reject) => {
      const fail = (error: Error): void => {
        if (signal?.aborted) reject(error)
        else if (deadline.aborted) reject(unavailable(`MemKernel did not answer within ${timeoutMs} ms`, error))
        else reject(unavailable(`cannot reach MemKernel on 127.0.0.1:${port} (start \`memkernel serve\`)`, error))
      }
      const req = request({
        host: '127.0.0.1', port, path, method, agent: false,
        signal: signal ? AbortSignal.any([signal, deadline]) : deadline,
        headers: {
          ...token !== undefined && { 'authorization': `Bearer ${token}` },
          ...data !== undefined && { 'content-type': 'application/json', 'content-length': data.length },
        },
      }, (res) => {
        const chunks: Buffer[] = []
        let size = 0
        res.on('error', fail)
        res.on('data', (chunk: Buffer) => {
          size += chunk.length
          if (size > MAX_RESPONSE_BYTES) res.destroy(new Error('response is too large'))
          else chunks.push(chunk)
        })
        res.on('end', () => {
          let value: unknown
          try {
            value = JSON.parse(Buffer.concat(chunks).toString('utf8'))
          } catch {
            // reported by the caller, after the status
          }
          const isObject = typeof value === 'object' && value !== null
          resolve({ status: res.statusCode, value: isObject ? value as Record<string, unknown> : undefined })
        })
      })
      req.on('error', fail)
      req.end(data)
    })
  }
}
