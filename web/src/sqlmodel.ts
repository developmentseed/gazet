/**
 * The text-to-SQL model in the browser: rl2-v31-q3-06b (Qwen3-0.6B fine-tuned on DuckDB spatial SQL), q4_k_m GGUF, run
 * by wllama. The prompt text is built here (src/sqlprompt.ts, byte-identical to training) and sent as a raw
 * completion, so the GGUF's own chat template plays no part. Greedy, at most 512 new tokens, as in evaluation.
 */

import { CacheManager, type LoadModelParams, Wllama } from '@wllama/wllama';
import wllamaWasm from '@wllama/wllama/esm/wasm/wllama.wasm?url';
import { chatText, extractSql, SQL_SYSTEM_PROMPT } from './sqlprompt.ts';

export interface SqlAnswer {
  sql: string;
  text: string;
  promptTokens: number;
  outputTokens: number;
  seconds: number;
}

/** Bytes of the model in wllama's cache (OPFS), or 0 if it is not there in full. */
export async function cachedBytes(url: string): Promise<number> {
  try {
    const cm = new CacheManager();
    const href = new URL(url, location.href).href;
    const name = await cm.getNameFromURL(href);
    const size = await cm.getSize(name);
    const meta = await cm.getMetadata(name);
    return size > 0 && (!meta?.originalSize || meta.originalSize === size) ? size : 0;
  } catch {
    return 0;
  }
}

export class SqlModel {
  private constructor(private readonly wllama: Wllama) {}

  static async load(
    url: string,
    onProgress: (loaded: number, total: number) => void,
    params: LoadModelParams = {},
  ): Promise<SqlModel> {
    const wllama = new Wllama({ default: wllamaWasm }, { suppressNativeLog: true });
    await wllama.loadModelFromUrl(new URL(url, location.href).href, {
      n_ctx: 4096,
      progressCallback: ({ loaded, total }) => onProgress(loaded, total),
      ...params,
    });
    return new SqlModel(wllama);
  }

  /** One user turn under the training system prompt; the answer as SQL. */
  async ask(user: string): Promise<SqlAnswer> {
    const t = performance.now();
    const res = await this.wllama.createCompletion({
      prompt: chatText(SQL_SYSTEM_PROMPT, user),
      max_tokens: 512,
      temperature: 0,
      cache_prompt: true,
    } as any);
    const text = res.choices[0]?.text ?? '';
    return {
      sql: extractSql(text),
      text,
      promptTokens: res.usage?.prompt_tokens ?? 0,
      outputTokens: res.usage?.completion_tokens ?? 0,
      seconds: (performance.now() - t) / 1000,
    };
  }

  threads(): number {
    return this.wllama.getNumThreads();
  }

  async unload(): Promise<void> {
    await this.wllama.exit();
  }
}
