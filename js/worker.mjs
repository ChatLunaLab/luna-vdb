import { createRequire } from 'node:module'

const require = createRequire(import.meta.url)
const mod = require('./worker.cjs')

export const { LunaWorker, createLunaWorker } = mod
export default mod
