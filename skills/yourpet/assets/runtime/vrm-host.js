/* Attach the shared player and menu to the user's selected native pet button. */
async function mountVrmPet(bindingConfig, options, size) {
  const binding = bindingConfig.miniBar ? PetMiniCompanion.mount(bindingConfig, size) :
    PetHostBinding.createHostBinding(bindingConfig);
  const stage = document.createElement('div');
  stage.dataset.petVrmStage = '';
  stage.style.cssText = 'position:absolute;inset:0;z-index:20;pointer-events:none;overflow:hidden';
  if (size && !bindingConfig.miniBar) {
    const [width, height] = size;
    binding.configureWindowEnvelope({
      sourceScale: 1, renderBounds: [0, 0, width, height], cssWidth: width, cssHeight: height
    }, size);
  }
  binding.button.append(stage);
  let player, picker, watchdog;
  let heartbeat = performance.now();
  const { outfits, actions, pets = [] } = options.manifest;
  const shared = Object.entries(actions).map(([id, action]) => ({id:'action/'+id, label:action.label}));
  const wardrobe = new Map();
  for (const pet of pets) for (const key of pet.outfits) wardrobe.set(key, pet);
  // A reload or rollback can remove the previously active outfit.
  if (!Object.hasOwn(outfits, options.outfit)) options.outfit = Object.keys(outfits)[0];
  const current = () => player.snapshot().outfitId;
  const owner = () => wardrobe.get(current());
  const lastWorn = new Map();
  function choices() {
    const keys = owner()?.outfits ?? Object.keys(outfits);
    return [
      ...shared,
      ...keys.map(id => ({id:'outfit/'+id, current:id===current(),
        label:'换装 · '+(outfits[id].label || bindingConfig.labels?.[id] || id)})),
      {id:'stop',label:'停止动作'}
    ];
  }
  async function choose(item) {
    if (item === 'stop') return player.stop();
    if (item.startsWith('action/')) return player.play(item.slice(7));
    const pet = item.startsWith('pet/') && pets.find(row => row.id === item.slice(4));
    if (pet && pet === owner()) return;
    const key = pet ? lastWorn.get(pet.id) ?? pet.outfits[0] : item.slice(7);
    const previous = current(), leaving = owner();
    await player.setOutfit(key);
    if (leaving) lastWorn.set(leaving.id, previous);
  }
  function greet(event) {
    if (event.isPrimary && event.button === 0) player.react?.();
  }
  function dispose() {
    binding.button.removeEventListener('pointerdown', greet);
    clearInterval(watchdog);
    picker?.destroy();
    player?.dispose();
    stage.remove();
    binding.restoreWindowEnvelope?.();
    binding.restoreHost();
  }
  try {
    player = await PetVrmPlayer.mount(stage, options);
    binding.assertCurrent();
    binding.hideHost?.();
    binding.button.addEventListener('pointerdown', greet);
    picker = PetgenActionPicker.mount({
      anchor:binding.button, scope:binding.button, position:'overlay', actions:choices, play:choose,
      pets:pets.length > 1 ? () => pets.map(pet => ({
        id:'pet/'+pet.id, label:pet.label, current:pet===owner()
      })) : undefined
    });
    const session = {
      dispose, player,
      pulse() {
        heartbeat = performance.now();
        const placement = binding.placement?.(picker.align);
        return {matches:binding.matches(),placement,petId:owner()?.id,petLabel:owner()?.label,...player.snapshot()};
      }
    };
    watchdog = setInterval(() => {
      if (performance.now() - heartbeat > 15000 || !binding.matches()) {
        dispose();
        if (window.__petVrmSession === session) delete window.__petVrmSession;
      }
    }, 1000);
    return session;
  } catch (error) {
    dispose();
    throw error;
  }
}
