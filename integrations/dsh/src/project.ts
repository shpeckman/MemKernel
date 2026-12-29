/** Which memory a session uses: one per git repository, or per directory outside of git. */

import { readFileSync, realpathSync, statSync } from 'node:fs'
import { basename, dirname, resolve } from 'node:path'

function canonical(path: string): string {
  try {
    return realpathSync.native(path)
  } catch {
    return resolve(path)
  }
}

/**
 * Main checkout of a linked git worktree, so that worktrees share one memory.
 * The link must be confirmed by the main repository: `root` has to be listed in
 * its `worktrees` folder. Otherwise downloaded code could point at another
 * project and read its memory. `root` must be canonical.
 */
function mainCheckout(root: string): string | undefined {
  try {
    const link = /^gitdir: (.+)$/m.exec(readFileSync(resolve(root, '.git'), 'utf8'))?.[1]?.trim()
    if (!link) return undefined
    // Resolved first: the paths in it are relative to where the folder really is, not to a symlink that leads there.
    const worktreeDir = canonical(resolve(root, link))
    const back = resolve(worktreeDir, readFileSync(resolve(worktreeDir, 'gitdir'), 'utf8').trim())
    // Not the `.git` files themselves: a planted one can be a symlink to a real one.
    if (canonical(dirname(back)) !== root) return undefined
    const commonDir = resolve(worktreeDir, readFileSync(resolve(worktreeDir, 'commondir'), 'utf8').trim())
    if (canonical(resolve(commonDir, 'worktrees')) !== dirname(worktreeDir)) return undefined
    return basename(commonDir) === '.git' ? canonical(dirname(commonDir)) : undefined
  } catch {
    return undefined // a submodule, or a stale link: the directory is its own project
  }
}

/** Absolute root directory that identifies the project of `cwd`. */
export function projectRoot(cwd: string): string {
  const start = canonical(cwd)
  for (let dir = start; ; dir = dirname(dir)) {
    const git = statSync(resolve(dir, '.git'), { throwIfNoEntry: false })
    if (git?.isDirectory()) return dir
    if (git?.isFile()) return mainCheckout(dir) ?? dir
    if (dirname(dir) === dir) return start
  }
}
