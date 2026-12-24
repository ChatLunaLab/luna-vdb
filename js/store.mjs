import { createRequire } from 'node:module'

const require = createRequire(import.meta.url)
const mod = require('./store.cjs')

export const { LunaStore, createLunaStore, createLunaFulltextStore } = mod
export default mod
