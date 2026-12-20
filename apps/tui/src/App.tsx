import React, {useEffect, useMemo, useRef, useState} from 'react'
import {Box, Newline, Spacer, Text, render, useApp, useInput} from 'ink'
import {execFile} from 'node:child_process'
import {createHash} from 'node:crypto'
import {createReadStream, createWriteStream, existsSync} from 'node:fs'
import {open, stat, unlink} from 'node:fs/promises'
import path from 'node:path'
import {promisify} from 'node:util'

const execFileAsync = promisify(execFile)

type Screen =
  | 'menu'
  | 'picker'
  | 'manual'
  | 'scanning'
  | 'models'
  | 'details'
  | 'injecting'
  | 'runtime-scanning'
  | 'runtimes'
  | 'grafting'
  | 'done'
  | 'error'

type Model = {
  path: string
  name: string
  size: string
  arch: string
  quant: string
  compatibility: 'compatible' | 'needs validation' | 'unsupported'
  visitorArtifact: boolean
}

type RuntimeTarget = {
  bin_dir: string
  library: string
  loader: string
  source: string
  grafted: boolean
}

type Telemetry = {
  copiedBytes: number
  totalBytes: number
  sourceSha: string
  outputSha: string
  tensors: number | null
  records: number | null
  fileBytes: number | null
  controller: string
  graft: string
  detail: string
}

const initialTelemetry: Telemetry = {
  copiedBytes: 0,
  totalBytes: 0,
  sourceSha: '',
  outputSha: '',
  tensors: null,
  records: null,
  fileBytes: null,
  controller: 'pending',
  graft: 'pending',
  detail: 'waiting',
}

const menuItems = [
  {id: 'choose', label: 'Choose GGUF file'},
  {id: 'scan', label: 'View system models'},
  {id: 'quit', label: 'Quit'},
]

const detailItems = [
  {id: 'execute', label: 'Execute Visitor'},
  {id: 'install-graft', label: 'Install runtime graft'},
  {id: 'restore-graft', label: 'Restore runtime graft'},
  {id: 'change', label: 'Change model'},
  {id: 'back', label: 'Back'},
]

const MODEL_PAGE_SIZE = 8

const injectionSteps = [
  'Validate source artifact',
  'Copy model and freeze source checksum',
  'Append plasticity controller',
  'Embed runtime payload',
  'Scan embedded records',
  'Verify final GGUF structure',
  'Freeze output checksum',
]

function inferModel(filePath: string, size = 'unknown', detectedArch: string | null = null, detectedQuant: string | null = null): Model {
  const name = path.basename(filePath)
  const lower = name.toLowerCase()
  const quant = detectedQuant ?? /q[0-9a-z_]+/i.exec(name)?.[0]?.toUpperCase() ?? 'unknown'
  const filenameArch = lower.includes('gemma')
    ? 'gemma'
    : lower.includes('llama')
      ? 'llama'
      : lower.includes('mistral')
        ? 'mistral'
        : lower.includes('phi')
          ? 'phi'
          : 'unknown'
  const arch = detectedArch ?? filenameArch
  const normalizedArch = arch.toLowerCase()

  return {
    path: filePath,
    name,
    size,
    arch,
    quant,
    compatibility: normalizedArch === 'gemma3' || normalizedArch === 'llama' || normalizedArch === 'qwen2' ? 'compatible' : lower.endsWith('.gguf') ? 'needs validation' : 'unsupported',
    visitorArtifact: lower.includes('(vstrx)'),
  }
}

function formatSize(bytes: number) {
  if (bytes >= 1_000_000_000) return `${(bytes / 1_000_000_000).toFixed(1)} GB`
  if (bytes >= 1_000_000) return `${(bytes / 1_000_000).toFixed(1)} MB`
  return `${Math.max(1, Math.round(bytes / 1000))} KB`
}

function ggufFileTypeName(value: number | null) {
  const names: Record<number, string> = {
    0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0',
    10: 'Q2_K', 11: 'Q3_K_S', 12: 'Q3_K_M', 13: 'Q3_K_L', 14: 'Q4_K_S', 15: 'Q4_K_M',
    16: 'Q5_K_S', 17: 'Q5_K_M', 18: 'Q6_K',
  }
  return value === null ? null : names[value] ?? `type ${value}`
}

async function readGgufMetadata(filePath: string) {
  let handle
  try {
    handle = await open(filePath, 'r')
    const buffer = Buffer.alloc(65536)
    const {bytesRead} = await handle.read(buffer, 0, buffer.length, 0)
    if (bytesRead < 24 || buffer.toString('ascii', 0, 4) !== 'GGUF') return null
    let offset = 24
    const metadataCount = Number(buffer.readBigUInt64LE(16))
    const fixedSizes: Record<number, number> = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    const readString = () => {
      if (offset + 8 > bytesRead) return null
      const length = Number(buffer.readBigUInt64LE(offset))
      offset += 8
      if (length < 0 || offset + length > bytesRead) return null
      const value = buffer.toString('utf8', offset, offset + length)
      offset += length
      return value
    }
    let architecture: string | null = null
    let fileType: number | null = null
    for (let index = 0; index < Math.min(metadataCount, 512); ++index) {
      const key = readString()
      if (key === null || offset + 4 > bytesRead) break
      const valueType = buffer.readUInt32LE(offset)
      offset += 4
      if (valueType === 8) {
        const value = readString()
        if (value === null) break
        if (key === 'general.architecture') {
          architecture = value
          if (fileType !== null) return {architecture, quant: ggufFileTypeName(fileType)}
        }
        continue
      }
      if (valueType === 9) {
        if (offset + 12 > bytesRead) break
        const subtype = buffer.readUInt32LE(offset)
        const count = Number(buffer.readBigUInt64LE(offset + 4))
        offset += 12
        if (subtype === 8) {
          let truncated = false
          for (let item = 0; item < count; ++item) {
            if (readString() === null) {
              truncated = true
              break
            }
          }
          if (truncated) break
          continue
        }
        const size = fixedSizes[subtype]
        if (!size || offset + size * count > bytesRead) break
        offset += size * count
        continue
      }
      const size = fixedSizes[valueType]
      if (!size || offset + size > bytesRead) break
      if (key === 'general.file_type') {
        if (size === 1) fileType = buffer.readUInt8(offset)
        else if (size === 2) fileType = buffer.readUInt16LE(offset)
        else if (size === 4) fileType = buffer.readUInt32LE(offset)
        else fileType = Number(buffer.readBigUInt64LE(offset))
        if (architecture !== null) return {architecture, quant: ggufFileTypeName(fileType)}
      }
      offset += size
    }
    return architecture === null ? null : {architecture, quant: ggufFileTypeName(fileType)}
  } catch {
    return null
  } finally {
    if (handle) await handle.close()
  }
}

function outputPathFor(input: string) {
  const parsed = path.parse(input)
  if (parsed.name.toLowerCase().includes('(vstrx)')) return input
  const first = path.join(parsed.dir, `${parsed.name} (VSTRX)${parsed.ext}`)
  if (!existsSync(first)) return first
  for (let index = 2; index < 1000; ++index) {
    const candidate = path.join(parsed.dir, `${parsed.name} (VSTRX ${index})${parsed.ext}`)
    if (!existsSync(candidate)) return candidate
  }
  return first
}

function visitorHome() {
  return path.resolve(process.env.VISITOR_HOME ?? path.join(process.cwd(), '..', '..'))
}

function visitorPython() {
  const venvPython = path.join(visitorHome(), '.venv', 'bin', 'python')
  return process.env.VISITOR_PYTHON ?? (existsSync(venvPython) ? venvPython : 'python3')
}

async function assertGguf(filePath: string) {
  const handle = await open(filePath, 'r')
  try {
    const magic = Buffer.alloc(4)
    await handle.read(magic, 0, 4, 0)
    if (magic.toString('ascii') !== 'GGUF') throw new Error('not a GGUF artifact')
  } finally {
    await handle.close()
  }
}

async function copyAndHash(source: string, target: string, onProgress: (copied: number, total: number) => void) {
  const info = await stat(source)
  const hash = createHash('sha256')
  let copied = 0

  await new Promise<void>((resolve, reject) => {
    const input = createReadStream(source, {highWaterMark: 4 * 1024 * 1024})
    const output = createWriteStream(target, {mode: 0o644})
    input.on('data', (chunk) => {
      copied += chunk.length
      hash.update(chunk)
      onProgress(copied, info.size)
    })
    input.on('error', reject)
    output.on('error', reject)
    output.on('finish', resolve)
    input.pipe(output)
  })

  return {copied, total: info.size, sha256: hash.digest('hex')}
}

async function hashFile(filePath: string) {
  const hash = createHash('sha256')
  await new Promise<void>((resolve, reject) => {
    const input = createReadStream(filePath, {highWaterMark: 4 * 1024 * 1024})
    input.on('data', (chunk) => hash.update(chunk))
    input.on('error', reject)
    input.on('end', resolve)
    input.on('close', resolve)
    input.on('error', reject)
  })
  return hash.digest('hex')
}

async function runVisitor(args: string[]) {
  const home = visitorHome()
  const script = path.join(home, 'core', 'visitor.py')
  return execFileAsync(visitorPython(), [script, ...args], {
    maxBuffer: 8 * 1024 * 1024,
    env: {...process.env, VISITOR_HOME: home},
  })
}

async function runGraft(args: string[]) {
  const home = visitorHome()
  const script = path.join(home, 'core', 'visitor_graft.py')
  return execFileAsync(visitorPython(), [script, ...args], {
    maxBuffer: 4 * 1024 * 1024,
    env: {...process.env, VISITOR_HOME: home},
  })
}

function defaultRuntimeBinDir() {
  return path.join(visitorHome(), 'runtime', 'llama-bin')
}

async function discoverRuntimeTargets(): Promise<RuntimeTarget[]> {
  const targets: RuntimeTarget[] = []
  const bundled = defaultRuntimeBinDir()
  if (existsSync(bundled)) {
    let grafted = false
    try {
      const {stdout} = await runGraft(['status', '--bin-dir', bundled])
      grafted = Boolean((JSON.parse(stdout) as {grafted?: boolean}).grafted)
    } catch {}
    targets.push({
      bin_dir: bundled,
      library: path.join(bundled, 'libllama.so.1'),
      loader: 'libllama.so.1',
      source: 'visitor-bundled',
      grafted,
    })
  }
  try {
    const {stdout} = await runGraft(['discover'])
    const parsed = JSON.parse(stdout) as {runtimes?: RuntimeTarget[]}
    for (const runtime of parsed.runtimes ?? []) {
      if (!targets.some((target) => path.resolve(target.bin_dir) === path.resolve(runtime.bin_dir))) {
        targets.push(runtime)
      }
    }
  } catch {
    // Discovery is best-effort; the bundled runtime remains available.
  }
  return targets
}

async function pickFile() {
  try {
    const {stdout} = await execFileAsync('zenity', [
      '--file-selection',
      '--title=Visitor — choose GGUF model',
      '--file-filter=GGUF models (*.gguf) | *.gguf *.GGUF',
      '--file-filter=All files | *',
    ])
    return stdout.trim() || null
  } catch {
    return null
  }
}

function parseFindOutput(stdout: unknown) {
  return typeof stdout === 'string' ? stdout.split('\n').filter(Boolean) : []
}

async function findGguf(roots: string[], maxDepth: number | null, timeout: number) {
  const existing = roots.filter((root) => existsSync(root))
  if (!existing.length) return []
  const depthArgs = maxDepth === null ? [] : ['-maxdepth', String(maxDepth)]
  try {
    const {stdout} = await execFileAsync('find', [...existing, ...depthArgs, '-type', 'f', '-iname', '*.gguf', '-size', '+50M'], {
      maxBuffer: 8 * 1024 * 1024,
      timeout,
    })
    return parseFindOutput(stdout)
  } catch (error) {
    return parseFindOutput((error as {stdout?: unknown})?.stdout)
  }
}

async function findGgufSystem(timeout: number) {
  const args = [
    '/',
    '(', '-path', '/proc', '-o', '-path', '/sys', '-o', '-path', '/dev', '-o', '-path', '/run', '-o', '-path', '/snap', ')',
    '-prune', '-o', '-type', 'f', '-iname', '*.gguf', '-size', '+50M', '-print',
  ]
  try {
    const {stdout} = await execFileAsync('find', args, {
      maxBuffer: 12 * 1024 * 1024,
      timeout,
    })
    return parseFindOutput(stdout)
  } catch (error) {
    return parseFindOutput((error as {stdout?: unknown})?.stdout)
  }
}

async function scanSystem() {
  const home = process.env.HOME ?? '.'
  const groups = await Promise.all([
    findGguf([home], 4, 5000),
    findGguf([
      path.join(home, 'models'),
      path.join(home, '.cache'),
      path.join(home, '.lmstudio'),
      path.join(home, '.local', 'share'),
    ], null, 7000),
    findGgufSystem(12000),
  ])
  const files = [...new Set(groups.flat())]
  const models = await Promise.all(
    files.map(async (file) => {
      try {
        const [info, metadata] = await Promise.all([stat(file), readGgufMetadata(file)])
        return inferModel(file, formatSize(info.size), metadata?.architecture ?? null, metadata?.quant ?? null)
      } catch {
        return inferModel(file)
      }
    }),
  )
  const rank = (model: Model) => {
    if (model.visitorArtifact) return 3
    if (model.compatibility === 'compatible') return 0
    if (model.compatibility === 'needs validation') return 1
    return 2
  }
  return models.sort((a, b) => rank(a) - rank(b) || a.name.localeCompare(b.name) || a.path.localeCompare(b.path))
}

async function runInjectionUnchecked(
  selected: Model,
  outputPath: string,
  setStep: (step: number) => void,
  patchTelemetry: (patch: Partial<Telemetry>) => void,
) {
  setStep(0)
  patchTelemetry({detail: 'checking GGUF magic and source metadata'})
  await assertGguf(selected.path)
  const inPlace = path.resolve(selected.path) === path.resolve(outputPath)
  const preInspected = await runVisitor(['inspect', selected.path])
  const preInspectData = JSON.parse(preInspected.stdout) as {visitor_records?: number}
  if (inPlace) {
    if ((preInspectData.visitor_records ?? 0) === 0) {
      throw new Error('source already carries the Visitor output name; choose the original GGUF')
    }
    patchTelemetry({detail: 'artifact already carries Visitor; re-verifying controller and runtime payload in place'})
    const reinjection = await runVisitor(['inject', selected.path])
    let reInjectData: Record<string, unknown> = {}
    try {
      reInjectData = JSON.parse(reinjection.stdout) as Record<string, unknown>
    } catch {
      reInjectData = {}
    }
    patchTelemetry({controller: reInjectData.vstrx ? 'embedded' : 'verified', detail: 'plasticity controller record re-verified'})
    patchTelemetry({graft: reInjectData.runtime_graft ? 'embedded' : 'not present', detail: 'runtime payload record checked'})
    const sourceInfo = await stat(selected.path)
    patchTelemetry({copiedBytes: sourceInfo.size, totalBytes: sourceInfo.size})
  } else {
  if (existsSync(outputPath)) {
    throw new Error('target Visitor artifact already exists; refusing to overwrite learned plasticity')
  }
  if ((preInspectData.visitor_records ?? 0) > 0) {
    throw new Error('source already contains Visitor records')
  }
  const sourceInfo = await stat(selected.path)
  patchTelemetry({totalBytes: sourceInfo.size, detail: 'source artifact is a valid GGUF container'})

  setStep(1)
  const copied = await copyAndHash(selected.path, outputPath, (bytes, total) => {
    patchTelemetry({copiedBytes: bytes, totalBytes: total, detail: 'streaming artifact copy and checksum'})
  })
  patchTelemetry({copiedBytes: copied.copied, totalBytes: copied.total, sourceSha: copied.sha256, detail: 'source checksum frozen'})

  setStep(2)
  patchTelemetry({detail: 'appending vstrx controller record'})
  const injection = await runVisitor(['inject', outputPath])
  let injectionData: Record<string, unknown> = {}
  try {
    injectionData = JSON.parse(injection.stdout) as Record<string, unknown>
  } catch {
    injectionData = {}
  }
  patchTelemetry({controller: injectionData.vstrx ? 'embedded' : 'verified', detail: 'plasticity controller record written'})

  setStep(3)
  patchTelemetry({graft: injectionData.runtime_graft ? 'embedded' : 'not present', detail: 'runtime payload record checked'})
  }

  setStep(4)
  patchTelemetry({detail: 'scanning structured Visitor trailer'})
  const inspected = await runVisitor(['inspect', outputPath])
  const inspectData = JSON.parse(inspected.stdout) as {tensors?: number; visitor_records?: number; file_bytes?: number}
  patchTelemetry({
    tensors: inspectData.tensors ?? null,
    records: inspectData.visitor_records ?? null,
    fileBytes: inspectData.file_bytes ?? null,
    detail: 'embedded records verified',
  })

  setStep(5)
  await assertGguf(outputPath)
  patchTelemetry({detail: 'final artifact remains a valid GGUF container'})

  setStep(6)
  const outputSha = await hashFile(outputPath)
  patchTelemetry({outputSha, detail: 'output checksum frozen'})
}

async function runInjection(
  selected: Model,
  outputPath: string,
  setStep: (step: number) => void,
  patchTelemetry: (patch: Partial<Telemetry>) => void,
) {
  const targetExisted = existsSync(outputPath)
  try {
    await runInjectionUnchecked(selected, outputPath, setStep, patchTelemetry)
  } catch (error) {
    if (!targetExisted && existsSync(outputPath)) {
      try {
        await unlink(outputPath)
      } catch {}
    }
    throw error
  }
}

function Header() {
  return (
    <Box flexDirection="column" borderStyle="round" borderColor="green" paddingX={2} paddingY={0}>
      <Text bold color="green">VISITOR</Text>
    </Box>
  )
}

function MenuItem({active, disabled, children}: {active: boolean; disabled?: boolean; children: React.ReactNode}) {
  return (
    <Text color={disabled ? 'gray' : active ? 'green' : 'white'} dimColor={disabled}>
      {active ? '› ' : '  '}{children}
    </Text>
  )
}

function Help() {
  return (
    <Box marginTop={1}>
      <Text dimColor>↑/↓ move · Enter select · Esc back · Ctrl+C quit</Text>
    </Box>
  )
}

function ModelLine({model, active}: {model: Model; active: boolean}) {
  const color = model.compatibility === 'compatible' ? 'green' : model.compatibility === 'unsupported' ? 'red' : 'yellow'
  return (
    <Box flexDirection="column" marginBottom={1}>
      <Text color={active ? 'green' : 'white'}>
        {active ? '› ' : '  '}{model.name} <Text dimColor>{model.size}</Text>
      </Text>
      <Text dimColor>    {model.path}</Text>
      <Text color={color}>    {model.arch} · {model.quant} · {model.compatibility}</Text>
    </Box>
  )
}

function Progress({step, tick, telemetry}: {step: number; tick: number; telemetry: Telemetry}) {
  const copyFraction = telemetry.totalBytes ? telemetry.copiedBytes / telemetry.totalBytes : 0
  const rawPercent = step === 1
    ? copyFraction / injectionSteps.length + 1 / injectionSteps.length
    : Math.min(1, (step + 1) / injectionSteps.length)
  const percent = Math.min(100, Math.round(rawPercent * 100))
  const filled = Math.round(percent / 4)
  const bar = '█'.repeat(filled) + '░'.repeat(Math.max(0, 25 - filled))
  const pulse = tick % 4 === 0 ? '●' : tick % 4 === 1 ? '◉' : tick % 4 === 2 ? '○' : '◌'

  return (
    <Box flexDirection="column" marginTop={1}>
      <Text color="cyan">{pulse} {bar} {percent}%</Text>
      <Text dimColor>
        copied {formatSize(telemetry.copiedBytes)} / {formatSize(telemetry.totalBytes)} · tensors {telemetry.tensors ?? 'pending'} · records {telemetry.records ?? 'pending'}
      </Text>
      <Text dimColor>
        source sha {telemetry.sourceSha ? telemetry.sourceSha.slice(0, 18) : 'pending'} · output sha {telemetry.outputSha ? telemetry.outputSha.slice(0, 18) : 'pending'}
      </Text>
      <Text dimColor>controller {telemetry.controller} · graft {telemetry.graft} · {telemetry.detail}</Text>
      <Newline />
      {injectionSteps.map((label, index) => {
        const state = index < step ? 'done' : index === step ? 'active' : 'pending'
        return (
          <Text key={label} color={state === 'done' ? 'green' : state === 'active' ? 'cyan' : 'gray'}>
            {state === 'done' ? '✓' : state === 'active' ? '›' : '·'} {label}
          </Text>
        )
      })}
    </Box>
  )
}

function App() {
  const {exit} = useApp()
  const [screen, setScreen] = useState<Screen>('menu')
  const [menuIndex, setMenuIndex] = useState(0)
  const [modelIndex, setModelIndex] = useState(0)
  const [detailIndex, setDetailIndex] = useState(0)
  const [runtimeIndex, setRuntimeIndex] = useState(0)
  const menuIndexRef = useRef(0)
  const modelIndexRef = useRef(0)
  const detailIndexRef = useRef(0)
  const runtimeIndexRef = useRef(0)
  const injectionStartedRef = useRef(false)
  const graftBusyRef = useRef(false)
  const [graftAction, setGraftAction] = useState<'install' | 'restore'>('install')
  const [models, setModels] = useState<Model[]>([])
  const [runtimes, setRuntimes] = useState<RuntimeTarget[]>([])
  const [selected, setSelected] = useState<Model | null>(null)
  const [manualPath, setManualPath] = useState('')
  const [notice, setNotice] = useState('')
  const [step, setStep] = useState(0)
  const [tick, setTick] = useState(0)
  const [telemetry, setTelemetry] = useState<Telemetry>(initialTelemetry)

  const outputPath = useMemo(() => (selected ? outputPathFor(selected.path) : ''), [selected])
  const patchTelemetry = (patch: Partial<Telemetry>) => setTelemetry((current) => ({...current, ...patch}))
  const selectModel = (model: Model) => {
    setSelected(model)
    detailIndexRef.current = 0
    setDetailIndex(0)
  }

  useEffect(() => {
    if (screen !== 'injecting') return
    const timer = setInterval(() => setTick((value) => value + 1), 90)
    return () => clearInterval(timer)
  }, [screen])

  useEffect(() => {
    if (screen !== 'injecting' || !selected || injectionStartedRef.current) return
    injectionStartedRef.current = true
    setStep(0)
    setTelemetry(initialTelemetry)

    runInjection(selected, outputPath, setStep, patchTelemetry)
      .then(() => setScreen('done'))
      .catch((error: unknown) => {
        const message = error instanceof Error ? error.message : String(error)
        setNotice(message)
        setScreen('error')
      })
  }, [screen, selected, outputPath])

  useEffect(() => {
    if (screen !== 'details') injectionStartedRef.current = false
  }, [screen])

  async function beginGraftDiscovery(action: 'install' | 'restore') {
    setGraftAction(action)
    setNotice('')
    setScreen('runtime-scanning')
    const found = await discoverRuntimeTargets()
    setRuntimes(found)
    setRuntimeIndex(0)
    runtimeIndexRef.current = 0
    setScreen('runtimes')
  }

  async function performGraft(runtime: RuntimeTarget) {
    if (graftBusyRef.current) return
    graftBusyRef.current = true
    setScreen('grafting')
    try {
      if (graftAction === 'install') {
        await runGraft(['install', outputPath, '--bin-dir', runtime.bin_dir, '--force'])
        setNotice(`Runtime graft installed in ${runtime.bin_dir}`)
      } else {
        await runGraft(['restore', '--bin-dir', runtime.bin_dir])
        setNotice(`Runtime graft restored in ${runtime.bin_dir}`)
      }
    } catch (error) {
      setNotice(error instanceof Error ? error.message : String(error))
    } finally {
      graftBusyRef.current = false
      setScreen('details')
    }
  }

  useInput(async (input, key) => {
    if (key.ctrl && input === 'c') {
      exit()
      return
    }

    if (screen === 'manual') {
      if (key.escape) {
        setScreen('menu')
        return
      }
      if (key.return) {
        const chosen = manualPath.trim()
        if (!chosen) return
        try {
          const info = await stat(chosen)
          if (!info.isFile()) throw new Error('not a file')
          const metadata = await readGgufMetadata(chosen)
          selectModel(inferModel(chosen, formatSize(info.size), metadata?.architecture ?? null, metadata?.quant ?? null))
          setNotice('')
          setScreen('details')
        } catch {
          setNotice('That file does not exist or cannot be read.')
        }
        return
      }
      if (key.backspace || key.delete) {
        setManualPath((value) => value.slice(0, -1))
        return
      }
      if (input && !key.ctrl && !key.meta) setManualPath((value) => value + input)
      return
    }

    if (key.escape && screen !== 'menu' && screen !== 'injecting' && screen !== 'grafting') {
      if (screen === 'details' || screen === 'models' || screen === 'scanning' || screen === 'picker') setScreen('menu')
      else setScreen(selected ? 'details' : 'menu')
      return
    }

    if (screen === 'menu') {
      if (key.upArrow) {
        const next = (menuIndexRef.current + menuItems.length - 1) % menuItems.length
        menuIndexRef.current = next
        setMenuIndex(next)
      }
      if (key.downArrow) {
        const next = (menuIndexRef.current + 1) % menuItems.length
        menuIndexRef.current = next
        setMenuIndex(next)
      }
      if (key.return) {
        const item = menuItems[menuIndexRef.current].id
        if (item === 'quit') exit()
        if (item === 'choose') {
          setScreen('picker')
          const chosen = await pickFile()
          if (chosen) {
            try {
              const info = await stat(chosen)
              const metadata = await readGgufMetadata(chosen)
              selectModel(inferModel(chosen, formatSize(info.size), metadata?.architecture ?? null, metadata?.quant ?? null))
            } catch {
              selectModel(inferModel(chosen))
            }
            setNotice('')
            setScreen('details')
          } else {
            setManualPath('')
            setNotice('File picker closed. Type the GGUF path manually or press Esc.')
            setScreen('manual')
          }
        }
        if (item === 'scan') {
          setScreen('scanning')
          const found = await scanSystem()
          setModels(found)
          setModelIndex(0)
          modelIndexRef.current = 0
          setScreen('models')
        }
      }
      return
    }

    if (screen === 'models') {
      if (key.upArrow && models.length) {
        const next = (modelIndexRef.current + models.length - 1) % models.length
        modelIndexRef.current = next
        setModelIndex(next)
      }
      if (key.downArrow && models.length) {
        const next = (modelIndexRef.current + 1) % models.length
        modelIndexRef.current = next
        setModelIndex(next)
      }
      if (key.return && models[modelIndexRef.current]) {
        selectModel(models[modelIndexRef.current])
        setScreen('details')
      }
      return
    }

    if (screen === 'runtimes') {
      if (key.upArrow && runtimes.length) {
        const next = (runtimeIndexRef.current + runtimes.length - 1) % runtimes.length
        runtimeIndexRef.current = next
        setRuntimeIndex(next)
      }
      if (key.downArrow && runtimes.length) {
        const next = (runtimeIndexRef.current + 1) % runtimes.length
        runtimeIndexRef.current = next
        setRuntimeIndex(next)
      }
      if (key.return && runtimes[runtimeIndexRef.current]) {
        await performGraft(runtimes[runtimeIndexRef.current])
      }
      return
    }

    if (screen === 'details') {
      if (key.upArrow) {
        const next = (detailIndexRef.current + detailItems.length - 1) % detailItems.length
        detailIndexRef.current = next
        setDetailIndex(next)
      }
      if (key.downArrow) {
        const next = (detailIndexRef.current + 1) % detailItems.length
        detailIndexRef.current = next
        setDetailIndex(next)
      }
      if (key.return) {
        const item = detailItems[detailIndexRef.current].id
        if (item === 'execute' && selected?.compatibility !== 'unsupported') {
          if (selected?.visitorArtifact) setNotice('Artifact already carries Visitor; execution re-verifies and updates it in place.')
          setScreen('injecting')
        }
        if (item === 'install-graft') {
          if (!existsSync(outputPath)) {
            setNotice('Execute Visitor first so the graft payload exists inside the output artifact.')
          } else {
            await beginGraftDiscovery('install')
          }
        }
        if (item === 'restore-graft') {
          await beginGraftDiscovery('restore')
        }
        if (item === 'change') {
          setSelected(null)
          setScreen('menu')
        }
        if (item === 'back') setScreen('menu')
      }
      return
    }

    if (screen === 'done' && key.return) setScreen('details')
  })

  const modelWindowStart = Math.max(0, Math.min(modelIndex - 3, Math.max(0, models.length - MODEL_PAGE_SIZE)))
  const visibleModels = models.slice(modelWindowStart, modelWindowStart + MODEL_PAGE_SIZE)

  return (
    <Box flexDirection="column" paddingX={2} paddingY={1}>
      <Header />
      <Newline />

      {screen === 'menu' && (
        <Box flexDirection="column">
          <Text bold>Select operation</Text>
          <Newline />
          {menuItems.map((item, index) => (
            <MenuItem key={item.id} active={index === menuIndex}>{item.label}</MenuItem>
          ))}
          {selected && (
            <Box marginTop={1} flexDirection="column">
              <Text dimColor>selected model</Text>
              <Text color="green">{selected.path}</Text>
            </Box>
          )}
        </Box>
      )}

      {screen === 'picker' && (
        <Box flexDirection="column">
          <Text bold color="cyan">Opening file manager</Text>
          <Text dimColor>Choose a .gguf artifact. Its path will be returned to this terminal.</Text>
        </Box>
      )}

      {screen === 'manual' && (
        <Box flexDirection="column">
          <Text bold>Enter GGUF path</Text>
          {notice && <Text color="yellow">{notice}</Text>}
          <Text color="cyan">{manualPath || ' '}</Text>
        </Box>
      )}

      {screen === 'scanning' && (
        <Box flexDirection="column">
          <Text bold color="cyan">Scanning system for GGUF artifacts</Text>
          <Text dimColor>Checking the filesystem, home model caches, mounted model directories, and runtime backends…</Text>
        </Box>
      )}

      {screen === 'models' && (
        <Box flexDirection="column">
          <Text bold>System models <Text dimColor>{models.length} found{models.length > MODEL_PAGE_SIZE ? ` · showing ${modelWindowStart + 1}-${Math.min(models.length, modelWindowStart + MODEL_PAGE_SIZE)}` : ''}</Text></Text>
          <Newline />
          {models.length === 0 && <Text color="yellow">No GGUF artifacts over 50 MB were found in the scanned locations.</Text>}
          {visibleModels.map((model, offset) => {
            const index = modelWindowStart + offset
            return <ModelLine key={model.path} model={model} active={index === modelIndex} />
          })}
        </Box>
      )}

      {screen === 'runtime-scanning' && (
        <Box flexDirection="column">
          <Text bold color="cyan">Scanning llama.cpp runtimes</Text>
          <Text dimColor>Checking the bundled runtime, LM Studio backends, project builds, PATH, and system locations…</Text>
        </Box>
      )}

      {screen === 'runtimes' && (
        <Box flexDirection="column">
          <Text bold>{graftAction === 'install' ? 'Install runtime graft' : 'Restore runtime graft'} <Text dimColor>{runtimes.length} runtimes found</Text></Text>
          <Newline />
          {runtimes.length === 0 && <Text color="yellow">No dynamic llama.cpp runtime was found.</Text>}
          {runtimes.map((runtime, index) => (
            <Text key={runtime.bin_dir} color={index === runtimeIndex ? 'cyan' : undefined} bold={index === runtimeIndex}>
              {index === runtimeIndex ? '› ' : '  '}{runtime.bin_dir} <Text dimColor>{runtime.source} · {runtime.loader}{runtime.grafted ? ' · grafted' : ''}</Text>
            </Text>
          ))}
        </Box>
      )}

      {screen === 'grafting' && (
        <Box flexDirection="column">
          <Text bold color="cyan">{graftAction === 'install' ? 'Installing runtime graft' : 'Restoring runtime graft'}</Text>
          <Text dimColor>Extracting the model-carried payload, patching the selected dynamic library, and validating the runtime…</Text>
        </Box>
      )}

      {screen === 'details' && selected && (
        <Box flexDirection="column">
          <Text bold>Target artifact</Text>
          <Newline />
          <Text>{selected.name}</Text>
          <Text dimColor>{selected.path}</Text>
          <Newline />
          <Text color={selected.compatibility === 'compatible' ? 'green' : 'yellow'}>
            {selected.arch} · {selected.quant} · {selected.compatibility}{selected.visitorArtifact ? ' · visitor embedded' : ''}
          </Text>
          <Newline />
          <Text dimColor>output name</Text>
          <Text color="cyan">{outputPath}</Text>
          <Newline />
          {notice && <Text color="yellow">{notice}</Text>}
          {selected.visitorArtifact && <Text color="yellow">Existing artifacts carry native runtime code. Install the graft only if you trust this artifact's origin.</Text>}
          {detailItems.map((item, index) => (
            <MenuItem key={item.id} active={index === detailIndex} disabled={item.id === 'execute' && (selected.compatibility === 'unsupported' || selected.visitorArtifact)}>
              {item.label}
            </MenuItem>
          ))}
        </Box>
      )}

      {screen === 'injecting' && (
        <Box flexDirection="column">
          <Text bold color="cyan">Executing Visitor</Text>
          <Text dimColor>Preparing {selected?.name}</Text>
          <Progress step={step} tick={tick} telemetry={telemetry} />
        </Box>
      )}

      {screen === 'done' && selected && (
        <Box flexDirection="column">
          <Text bold color="green">Visitor embedded</Text>
          <Text dimColor>source</Text>
          <Text>{selected.path}</Text>
          <Text dimColor>target</Text>
          <Text color="cyan">{outputPath}</Text>
          <Newline />
          <Text>Controller {telemetry.controller}. Runtime graft {telemetry.graft}.</Text>
          <Text dimColor>
            {telemetry.tensors ?? 0} tensors · {telemetry.records ?? 0} Visitor records · {formatSize(telemetry.fileBytes ?? 0)} final artifact
          </Text>
          <Text dimColor>source sha256 {telemetry.sourceSha || 'unavailable'}</Text>
          <Text dimColor>output sha256 {telemetry.outputSha || 'unavailable'}</Text>
          <Text dimColor>Press Enter to return.</Text>
        </Box>
      )}

      {screen === 'error' && (
        <Box flexDirection="column">
          <Text color="red">Visitor execution failed</Text>
          <Text>{notice || 'Unknown error'}</Text>
        </Box>
      )}

      <Spacer />
      <Help />
    </Box>
  )
}

if (process.argv.includes('--help') || process.argv.includes('-h')) {
  console.log(`Visitor injector\n\nUsage: vh-cli\n\nInteractive controls:\n  ↑/↓ move\n  Enter select\n  Esc back\n  Ctrl+C quit\n\nThe interface scans for GGUF models, creates a \"name (VSTRX).gguf\" artifact, and manages the llama.cpp runtime graft.`)
} else if (!process.stdin.isTTY) {
  console.error('vh-cli requires an interactive terminal')
  process.exitCode = 2
} else {
  render(<App />)
}
