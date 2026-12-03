# Utilitaires Vulkan de soumission et de mémoire (0.3)

<sub>[English](vk-utilities.md) · [Français](vk-utilities.fr.md)</sub>

CyNNL 0.3 expose quatre petits utilitaires qu’il utilise lui-même et que le code hôte peut adopter. Aucun ne crée de `VkInstance`, de `VkDevice` ni de `VkQueue` : ils travaillent sur la file, le pool de commandes et le périphérique que votre moteur possède déjà, via `cynnl::vk::VkContext`. Les erreurs sont renvoyées sous forme de `Status` / `Result<T>` ; aucune exception ne traverse l’API.

| En-tête | Classe | Rôle |
|---|---|---|
| `cynnl/vk/submit.hpp` | `SubmitContext` | Soumissions asynchrones avec tickets (anneau de command buffers et de fences). |
| `cynnl/vk/staging.hpp` | `StagingRing` | Un buffer visible par l’hôte, mappé en permanence et utilisé comme anneau de staging. |
| `cynnl/vk/allocator.hpp` | `DeviceAllocator` | Sous-allocateur par blocs de `VkDeviceMemory`, utilisé par `GpuBuffer::createSuballocated`. |
| `cynnl/vk/retire.hpp` | `RetireQueue` | Destruction différée des ressources encore référencées par du travail en vol. |

`SubmitContext` et `StagingRing` ne sont pas thread-safe : Vulkan exige une synchronisation externe de la file et du pool de commandes. `DeviceAllocator` est thread-safe.

## SubmitContext

```cpp
#include "cynnl/vk/submit.hpp"

cynnl::vk::SubmitContextDesc desc;
desc.ringSize = 3;                         // soumissions en vol
desc.commandPool = hostPool;               // VK_NULL_HANDLE : CyNNL crée son propre pool
desc.poolAllowsCommandBufferReset = true;  // hostPool a RESET_COMMAND_BUFFER_BIT

auto sc = cynnl::vk::SubmitContext::create(ctx, hostQueue, desc);
if (!sc.ok()) return sc.status();
cynnl::vk::SubmitContext submit = std::move(sc.value());

auto ticket = submit.submitAsync([&](VkCommandBuffer cmd) {
    ctx.barrierAllComputeTransfer(cmd);
    network.recordInfer(cmd, in.slice(), out.slice(), count);
    ctx.barrierToHost(cmd);
});
if (!ticket.ok()) return ticket.status();

// ... travail CPU ...
if (!submit.isComplete(ticket.value())) {
    cynnl::Status st = submit.wait(ticket.value());   // ou wait(ticket, timeoutNs)
}
```

- `submitAsync` enregistre le callback entre `vkBeginCommandBuffer` et `vkEndCommandBuffer` (soumission unique) puis le soumet avec la fence du slot. Les tickets sont monotones : 1, 2, 3… ; le ticket nul (`value == 0`) est toujours terminé.
- Un slot de l’anneau n’est réutilisé qu’une fois sa fence signalée : `submitAsync` attend donc quand `ringSize` soumissions sont encore en vol.
- `wait(ticket, timeoutNs)` renvoie `StatusCode::OutOfRange` en cas de délai dépassé, `InvalidArgument` pour un ticket jamais émis et `DeviceError` (avec `Status::vkResult`) pour tout autre `VkResult` (par exemple `VK_ERROR_DEVICE_LOST`).
- `completedValue()` est la plus grande valeur V telle que tous les tickets ≤ V sont terminés ; c’est un token tout prêt pour `RetireQueue::collectGarbage`.
- Si le pool hôte a été créé sans `VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT`, laissez `poolAllowsCommandBufferReset = false` : un slot réutilisé libère alors son command buffer et en alloue un nouveau.
- Le destructeur attend les soumissions de ce contexte, puis libère ses command buffers et ses fences. `submitOneShot()` est inchangé.

## StagingRing

```cpp
#include "cynnl/vk/staging.hpp"

cynnl::vk::StagingRingDesc rd;
rd.capacity = 16ull << 20;
auto ringRes = cynnl::vk::StagingRing::create(ctx, submit, rd);
cynnl::vk::StagingRing ring = std::move(ringRes.value());

auto alloc = ring.allocate(bytes, 16);          // {buffer, offset, size, mapped}
std::memcpy(alloc.value().mapped, src, bytes);
auto t = submit.submitAsync([&](VkCommandBuffer cmd) {
    (void)ring.recordUpload(cmd, alloc.value(), deviceBuffer.slice(0, bytes)); // flush puis copie
    ctx.barrierTransferToCompute(cmd);
});
ring.retire(t.value());   // tout ce qui a été alloué depuis le dernier retire() est libéré quand t se termine
```

- Le buffer est mappé une seule fois, à la création. La mémoire est `HOST_VISIBLE`, avec une préférence pour `StagingRingDesc::preferredMemory` (`HOST_COHERENT` par défaut ; `HOST_CACHED` convient à la relecture, `DEVICE_LOCAL` au resizable BAR).
- Quand l’anneau est plein, `allocate` récupère l’espace terminé, puis attend le plus ancien ticket retiré (`waitIfFull = false` renvoie `OutOfRange` à la place). L’espace des allocations jamais retirées ne peut pas être récupéré ; `allocate` échoue alors avec `OutOfRange`.
- Sur une mémoire non cohérente, `flush` et `invalidate` arrondissent la plage à `nonCoherentAtomSize`. `recordUpload` fait le flush lui-même. Pour une relecture : `recordDownload`, `ctx.barrierToHost(cmd)`, attente du ticket, `invalidate(alloc)`, puis lecture de `alloc.mapped`.
- L’anneau partage l’état du `SubmitContext`, qui peut donc être déplacé ensuite. Une fois ce dernier détruit, tous les tickets retirés comptent comme terminés.

## DeviceAllocator et GpuBuffer::createSuballocated

Chaque `vkAllocateMemory` compte dans `maxMemoryAllocationCount`. La spécification ne garantit que 4096, et les pilotes Windows annoncent souvent exactement cette valeur. `GpuBuffer::create` fait toujours une allocation dédiée par buffer. `DeviceAllocator` découpe au contraire de nombreux buffers dans de grands blocs.

```cpp
#include "cynnl/vk/allocator.hpp"

cynnl::vk::DeviceAllocatorDesc ad;
ad.blockSize = 64ull << 20;        // valeur par défaut
ad.freeEmptyBlocks = true;         // par défaut ; false garde les blocs vides jusqu’à releaseEmptyBlocks()
auto allocator = cynnl::vk::DeviceAllocator::create(ctx, ad);

auto buf = cynnl::vk::GpuBuffer::createSuballocated(
    ctx, allocator.value(), 4096,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
// buf.value().memory() est le bloc partagé, buf.value().memoryOffset() le début de la plage.
```

- Il y a une liste de blocs par type de mémoire. Quand `bufferImageGranularity > 1`, il y en a aussi une par classe de tiling (`AllocationTiling::Linear` / `Optimal`) : buffers et images optimales ne partagent donc jamais une page de granularité.
- Les blocs utilisent le premier emplacement libre (first fit) d’une liste triée par offset, et les plages libérées fusionnent avec leurs voisines. Les offsets respectent `VkMemoryRequirements::alignment`. Sur une mémoire visible par l’hôte non cohérente, ils sont aussi alignés et complétés à `nonCoherentAtomSize`.
- Les demandes au-delà de `dedicatedThreshold` (par défaut `blockSize / 2`) reçoivent leur propre `VkDeviceMemory`. Les blocs sont bornés à `maxMemoryAllocationSize`, et leur taille est divisée par deux quand le pilote signale un manque de mémoire.
- Les blocs visibles par l’hôte sont mappés en permanence. `GpuBuffer::uploadHost` et `downloadHost` utilisent ce mapping à l’offset de la sous-allocation. L’API brute (`allocate` / `free` / `flush` / `invalidate`) reste disponible pour d’autres ressources, par exemple des images.
- `destroy()` ou l’affectation par déplacement du `GpuBuffer` rend sa plage. Le buffer garde une référence sur l’état de l’allocateur : détruire l’objet `DeviceAllocator` en premier est donc sans danger.
- `stats()` indique les blocs, les allocations vivantes et les octets réservés et utilisés.

## RetireQueue

```cpp
#include "cynnl/vk/retire.hpp"

cynnl::vk::RetireQueue retire;

// Remplacement à chaud : l’ancien réseau peut encore servir à des command buffers en vol.
retire.retire(std::move(oldNetwork), ticket.value().value);   // ou index de frame, valeur de timeline
retire.retireCallback([dev, tbl, view]() { tbl->vkDestroyImageView(dev, view, nullptr); }, frame);

// Une fois par frame :
retire.collectGarbage(submit.completedValue());   // détruit toutes les entrées de token <= terminé
```

- La file accepte tout objet déplaçable (`GpuBuffer`, `VkNetwork`, `ComputeKernel`, `DescriptorArena`…) ou un callback, associé à un token `uint64_t`. CyNNL n’attend jamais ici : c’est l’hôte qui indique ce qui est terminé (fence d’un index de frame, `vkGetSemaphoreCounterValue`, `SubmitContext::completedValue()`).
- Les entrées sont détruites dans l’ordre de retrait. Le destructeur détruit les entrées restantes : ne détruisez donc la file qu’une fois le GPU inactif pour ces ressources.
- La file n’est pas thread-safe. Un destructeur peut retirer d’autres objets dans la même file ; ils sont conservés pour une collecte ultérieure.
